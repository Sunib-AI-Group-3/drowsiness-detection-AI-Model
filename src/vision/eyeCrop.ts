'worklet';

import { EYE_CROP_RATIO, EYE_INPUT_SIZE, MAX_HEAD_TILT_DEG, MIN_EYE_CROP_PX, MIN_EYE_FACE_RATIO } from '../constants';

export interface Point {
  x: number;
  y: number;
}

export interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface EyeGeometry {
  /** Eye centers in RGB-buffer pixel coordinates. */
  left: Point;
  right: Point;
  /** Eye-line angle in degrees (atan2, image coordinates, y down). */
  angleDeg: number;
  eyeDist: number;
  cropSize: number;
  /** Face box in RGB-buffer coordinates. */
  faceBox: Rect;
  lookingAway: boolean;
}

/**
 * Map ML Kit face coords (upright unmirrored ML Kit frame space) to the RGB
 * buffer space produced by `scaleMode: 'contain'` (guaranteed 1:1 square pixels).
 */
export function computeEyeGeometry(
  leftPt: Point,
  rightPt: Point,
  bounds: Rect,
  faceFrameW: number,
  faceFrameH: number,
  bufW: number,
  bufH: number,
  isMirrored: boolean = false,
): EyeGeometry {
  'worklet';
  const scale =
    faceFrameW > 0 && faceFrameH > 0
      ? Math.min(bufW / faceFrameW, bufH / faceFrameH)
      : 1;
  const renderedW = faceFrameW > 0 ? faceFrameW * scale : bufW;
  const renderedH = faceFrameH > 0 ? faceFrameH * scale : bufH;
  const offsetX = (bufW - renderedW) * 0.5;
  const offsetY = (bufH - renderedH) * 0.5;

  const mapX = (x: number): number =>
    isMirrored ? bufW - offsetX - x * scale : offsetX + x * scale;
  const mapY = (y: number): number => offsetY + y * scale;

  const rawA = { x: mapX(leftPt.x), y: mapY(leftPt.y) };
  const rawB = { x: mapX(rightPt.x), y: mapY(rightPt.y) };

  // Order the two eyes left-to-right in RGB buffer coordinates (p1.x <= p2.x)
  // so dx >= 0 regardless of camera mirroring or ML Kit landmark perspective.
  // On a mirrored front-camera selfie, p1 (left side of image) is the user's left eye.
  const p1 = rawA.x <= rawB.x ? rawA : rawB;
  const p2 = rawA.x <= rawB.x ? rawB : rawA;
  const left = p1;
  const right = p2;

  const dx = p2.x - p1.x;
  const dy = p2.y - p1.y;
  const eyeDist = Math.sqrt(dx * dx + dy * dy);
  const angleDeg = (Math.atan2(dy, dx) * 180) / Math.PI;

  // Desktop: crop_size = max(32, int(eye_dist * 0.65)) on 1:1 square pixels
  const cropSize = Math.max(MIN_EYE_CROP_PX, Math.floor(EYE_CROP_RATIO * eyeDist));

  const boxW = bounds.width * scale;
  const boxX = isMirrored
    ? bufW - offsetX - (bounds.x * scale + boxW)
    : offsetX + bounds.x * scale;
  const faceBox: Rect = {
    x: boxX,
    y: mapY(bounds.y),
    width: boxW,
    height: bounds.height * scale,
  };

  const faceW = faceBox.width;
  const ratio = faceW > 0 ? eyeDist / faceW : 0;
  const lookingAway = Math.abs(angleDeg) > MAX_HEAD_TILT_DEG || ratio < MIN_EYE_FACE_RATIO;

  return { left, right, angleDeg, eyeDist, cropSize, faceBox, lookingAway };
}

/** Desktop `validate_and_extract_eye` position gates. */
export function eyePositionValid(
  cx: number,
  cy: number,
  bufW: number,
  bufH: number,
  faceBox: Rect,
  eyeDist: number,
): boolean {
  'worklet';
  if (cx < 0 || cx >= bufW || cy < 0 || cy >= bufH) {
    return false;
  }
  const marginX = faceBox.width * 0.15;
  const marginY = faceBox.height * 0.15;
  if (cx < faceBox.x - marginX || cx > faceBox.x + faceBox.width + marginX) {
    return false;
  }
  if (cy < faceBox.y - marginY || cy > faceBox.y + faceBox.height + marginY) {
    return false;
  }
  const faceRef = Math.max(faceBox.width, faceBox.height);
  if (faceRef <= 0) {
    return false;
  }
  const ratio = eyeDist / faceRef;
  return ratio >= 0.16 && ratio <= 0.8;
}

export function buildGammaLut(gamma: number): Uint8Array {
  'worklet';
  const lut = new Uint8Array(256);
  const inv = 1 / gamma;
  for (let i = 0; i < 256; i += 1) {
    lut[i] = Math.round(Math.pow(i / 255, inv) * 255);
  }
  return lut;
}

export interface CropStats {
  /** Std deviation of the grayscale central ROI (blur gate). */
  std: number;
  /** Mean vertical Sobel response of the central ROI (detail gate). */
  edge: number;
}

/**
 * Sample a rotation-aligned eye crop from the RGB buffer in TWO steps,
 * exactly like the desktop pipeline (cv2.warpAffine -> cv2.resize):
 *
 *   A. warp the crop_size x crop_size window around (cx, cy) with bilinear
 *      sampling and border replication (cv2.warpAffine + BORDER_REPLICATE)
 *   B. bilinear-upsample that window to 224x224 (cv2.resize INTER_LINEAR,
 *      half-pixel-center mapping, edge clamp)
 *
 * The two-step path matters: the model was trained on crops produced this
 * way, and a single-step resample keeps edges sharper than training data.
 *
 * `out` receives 224*224*3 float values in 0..255 (optionally gamma-corrected
 * for dark mode); `gray` is used as 224x224 scratch for the quality gates.
 */
export function buildEyeCrop(
  pixels: Uint8Array,
  bufW: number,
  bufH: number,
  cx: number,
  cy: number,
  angleDeg: number,
  cropSize: number,
  gammaLut: Uint8Array | null,
  out: Float32Array,
  gray: Float64Array,
): CropStats {
  'worklet';
  const S = EYE_INPUT_SIZE;
  const CS = Math.max(2, Math.floor(cropSize));

  // ---- Pass A: rotation-aligned warp to CS x CS -------------------------
  const warp = new Float32Array(CS * CS * 3);
  const half = (CS - 1) / 2;
  const a = (angleDeg * Math.PI) / 180;
  const cos = Math.cos(a);
  const sin = Math.sin(a);
  const maxW = bufW - 1;
  const maxH = bufH - 1;

  let wi = 0;
  for (let dy = 0; dy < CS; dy += 1) {
    const oy = dy - half;
    for (let dx = 0; dx < CS; dx += 1) {
      const ox = dx - half;
      // Destination offset -> source offset (rotate so the eye line is horizontal).
      let sx = cx + ox * cos - oy * sin;
      let sy = cy + ox * sin + oy * cos;
      if (sx < 0) sx = 0;
      else if (sx > maxW) sx = maxW;
      if (sy < 0) sy = 0;
      else if (sy > maxH) sy = maxH;

      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      const x1 = x0 + 1 <= maxW ? x0 + 1 : x0;
      const y1 = y0 + 1 <= maxH ? y0 + 1 : y0;
      const fx = sx - x0;
      const fy = sy - y0;
      const row0 = y0 * bufW;
      const row1 = y1 * bufW;

      const i00 = (row0 + x0) * 3;
      const i10 = (row0 + x1) * 3;
      const i01 = (row1 + x0) * 3;
      const i11 = (row1 + x1) * 3;

      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;

      warp[wi] = pixels[i00] * w00 + pixels[i10] * w10 + pixels[i01] * w01 + pixels[i11] * w11;
      warp[wi + 1] =
        pixels[i00 + 1] * w00 + pixels[i10 + 1] * w10 + pixels[i01 + 1] * w01 + pixels[i11 + 1] * w11;
      warp[wi + 2] =
        pixels[i00 + 2] * w00 + pixels[i10 + 2] * w10 + pixels[i01 + 2] * w01 + pixels[i11 + 2] * w11;
      wi += 3;
    }
  }

  // ---- Pass B: bilinear upsample CS x CS -> 224 x 224 -------------------
  // cv2.resize INTER_LINEAR mapping: src = (dst + 0.5) * scale - 0.5
  const inv = CS / S;
  const maxC = CS - 1;
  let di = 0;
  for (let dy = 0; dy < S; dy += 1) {
    let sy = (dy + 0.5) * inv - 0.5;
    if (sy < 0) sy = 0;
    else if (sy > maxC) sy = maxC;
    const y0 = Math.floor(sy);
    const y1 = y0 + 1 <= maxC ? y0 + 1 : y0;
    const fy = sy - y0;
    const row0 = y0 * CS;
    const row1 = y1 * CS;
    for (let dx = 0; dx < S; dx += 1) {
      let sx = (dx + 0.5) * inv - 0.5;
      if (sx < 0) sx = 0;
      else if (sx > maxC) sx = maxC;
      const x0 = Math.floor(sx);
      const x1 = x0 + 1 <= maxC ? x0 + 1 : x0;
      const fx = sx - x0;

      const i00 = (row0 + x0) * 3;
      const i10 = (row0 + x1) * 3;
      const i01 = (row1 + x0) * 3;
      const i11 = (row1 + x1) * 3;

      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;

      let r = warp[i00] * w00 + warp[i10] * w10 + warp[i01] * w01 + warp[i11] * w11;
      let g = warp[i00 + 1] * w00 + warp[i10 + 1] * w10 + warp[i01 + 1] * w01 + warp[i11 + 1] * w11;
      let b = warp[i00 + 2] * w00 + warp[i10 + 2] * w10 + warp[i01 + 2] * w01 + warp[i11 + 2] * w11;

      if (gammaLut != null) {
        r = gammaLut[r < 0 ? 0 : r > 255 ? 255 : Math.floor(r)];
        g = gammaLut[g < 0 ? 0 : g > 255 ? 255 : Math.floor(g)];
        b = gammaLut[b < 0 ? 0 : b > 255 ? 255 : Math.floor(b)];
      }

      out[di] = r;
      out[di + 1] = g;
      out[di + 2] = b;
      gray[dy * S + dx] = 0.299 * r + 0.587 * g + 0.114 * b;
      di += 3;
    }
  }

  // Quality gates on the central 60% ROI (desktop: pad = 20% of crop).
  const pad = Math.floor(S * 0.2);
  let sum = 0;
  let cnt = 0;
  for (let y = pad; y < S - pad; y += 1) {
    const row = y * S;
    for (let x = pad; x < S - pad; x += 1) {
      sum += gray[row + x];
      cnt += 1;
    }
  }
  const mean = sum / cnt;
  let varSum = 0;
  let edgeSum = 0;
  for (let y = pad; y < S - pad; y += 1) {
    const row = y * S;
    const rowUp = (y - 1) * S;
    const rowDown = (y + 1) * S;
    for (let x = pad; x < S - pad; x += 1) {
      const d = gray[row + x] - mean;
      varSum += d * d;
      const sobel =
        gray[rowDown + x - 1] +
        2 * gray[rowDown + x] +
        gray[rowDown + x + 1] -
        gray[rowUp + x - 1] -
        2 * gray[rowUp + x] -
        gray[rowUp + x + 1];
      edgeSum += sobel < 0 ? -sobel : sobel;
    }
  }
  // Scale Sobel gradient back to native crop-pixel scale so holding the phone
  // at arm's length (small cropSize upscaled to 224x224) doesn't shrink edge below threshold.
  return {
    std: Math.sqrt(varSum / cnt),
    edge: (edgeSum / cnt / 4) * (S / CS),
  };
}

export function blurCropInPlace(out: Float32Array, scratch?: Float32Array): void {
  'worklet';
  const S = EYE_INPUT_SIZE;
  const tmp = scratch ?? new Float32Array(S * S * 3);
  // Horizontal pass.
  for (let y = 0; y < S; y += 1) {
    const row = y * S;
    for (let x = 0; x < S; x += 1) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x < S - 1 ? x + 1 : S - 1;
      const base = (row + x) * 3;
      const lm = (row + xm) * 3;
      const lp = (row + xp) * 3;
      for (let c = 0; c < 3; c += 1) {
        tmp[base + c] = (out[lm + c] + 2 * out[base + c] + out[lp + c]) * 0.25;
      }
    }
  }
  // Vertical pass back into out.
  for (let y = 0; y < S; y += 1) {
    const row = y * S;
    const rowm = (y > 0 ? y - 1 : 0) * S;
    const rowp = (y < S - 1 ? y + 1 : S - 1) * S;
    for (let x = 0; x < S; x += 1) {
      const base = (row + x) * 3;
      const um = (rowm + x) * 3;
      const up = (rowp + x) * 3;
      for (let c = 0; c < 3; c += 1) {
        out[base + c] = (tmp[um + c] + 2 * tmp[base + c] + tmp[up + c]) * 0.25;
      }
    }
  }
}
