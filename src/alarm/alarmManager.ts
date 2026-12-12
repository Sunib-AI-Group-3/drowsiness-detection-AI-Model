/**
 * Alarm manager:
 *   - Level 3 (asleep): `alarm_siren.wav` at full volume + repeating vibration.
 *   - Level 2 (HIGH DROWSINESS): `pre_detect.wav` warning audio (stops automatically
 *     when awake again or escalated to full alarm).
 *
 * WAVs are bundled natively:
 *   Android: android/app/src/main/res/raw/{alarm_siren.wav, pre_detect.wav}
 *   iOS:     ios/DrowsyGuard/alarm_siren.wav (added to Copy Bundle Resources)
 */
import { Platform, Vibration } from 'react-native';
import Sound from 'react-native-sound';
import { WARNING_VOLUME } from '../constants';

// Use Android's dedicated Alarm stream so warnings/siren are audible even if Media volume is low.
Sound.setCategory(Platform.OS === 'android' ? 'Alarm' : 'Playback', false);

const VIBRATE_PATTERN = [0, 700, 300, 700, 300, 700, 300];

function loadBundledSound(filename: string, loops: number, volume = 1): Promise<Sound> {
  return new Promise<Sound>((resolve, reject) => {
    const s = new Sound(filename, Sound.MAIN_BUNDLE, (error: any) => {
      if (error) {
        console.warn(`[DrowsyGuard] failed to load ${filename}:`, error);
        reject(error);
        return;
      }
      s.setVolume(volume);
      s.setNumberOfLoops(loops);
      resolve(s);
    });
  });
}

export class AlarmManager {
  private sound: Sound | null = null;
  private warningSound: Sound | null = null;
  private initPromise: Promise<void> | null = null;
  private active = false;
  private warningActive = false;

  /** Preload both the siren and high-drowsiness warning audio. Safe to call twice. */
  init(): Promise<void> {
    if (this.initPromise != null) {
      return this.initPromise;
    }
    const alarmTask = loadBundledSound('alarm_siren.wav', -1).then((s) => {
      this.sound = s;
      if (this.active) {
        s.play();
      }
    });
    const warningTask = loadBundledSound('pre_detect.wav', -1, WARNING_VOLUME)
      .then((s) => {
        this.warningSound = s;
        if (this.warningActive && !this.active) {
          s.play();
        }
      })
      .catch(() => {
        // Optional on platforms without pre_detect.wav bundled
      });

    this.initPromise = Promise.all([alarmTask, warningTask]).then(() => undefined);
    return this.initPromise;
  }

  start(): void {
    if (this.active) {
      return;
    }
    this.stopWarning();
    this.active = true;
    const s = this.sound;
    if (s != null) {
      s.setVolume(1);
      s.setNumberOfLoops(-1);
      s.play();
    } else {
      this.init().catch(() => {});
    }
    Vibration.vibrate(VIBRATE_PATTERN, true);
  }

  stop(): void {
    this.active = false;
    if (this.sound != null) {
      this.sound.stop();
    }
    this.stopWarning();
    Vibration.cancel();
  }

  startWarning(): void {
    if (this.active || this.warningActive) {
      return;
    }
    this.warningActive = true;
    const w = this.warningSound;
    if (w != null) {
      w.setVolume(WARNING_VOLUME);
      w.setNumberOfLoops(-1);
      w.play();
    } else {
      this.init().catch(() => {});
    }
  }

  stopWarning(): void {
    this.warningActive = false;
    if (this.warningSound != null) {
      this.warningSound.stop();
    }
  }

  release(): void {
    this.stop();
    this.sound?.release();
    this.sound = null;
    this.warningSound?.release();
    this.warningSound = null;
  }
}
