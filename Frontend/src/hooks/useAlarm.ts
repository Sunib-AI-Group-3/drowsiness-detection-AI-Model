import { useCallback, useRef, useState } from 'react';

/** Simple WebAudio beeper used as the drowsiness alarm. */
export function useAlarm() {
  const [muted, setMuted] = useState(false);
  const ctxRef = useRef<AudioContext | null>(null);
  const stopRef = useRef<(() => void) | null>(null);

  const start = useCallback(() => {
    if (muted || stopRef.current) return;
    try {
      const Ctor = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = ctxRef.current ?? new Ctor();
      ctxRef.current = ctx;
      if (ctx.state === 'suspended') void ctx.resume();

      const gain = ctx.createGain();
      gain.gain.value = 0;
      gain.connect(ctx.destination);

      const osc = ctx.createOscillator();
      osc.type = 'square';
      osc.frequency.value = 880;
      osc.connect(gain);
      osc.start();

      const on = () => {
        gain.gain.setTargetAtTime(0.045, ctx.currentTime, 0.02);
      };
      const off = () => {
        gain.gain.setTargetAtTime(0, ctx.currentTime, 0.05);
      };
      const interval = window.setInterval(() => {
        on();
        window.setTimeout(off, 180);
      }, 450);
      on();

      stopRef.current = () => {
        window.clearInterval(interval);
        try {
          gain.gain.setTargetAtTime(0, ctx.currentTime, 0.02);
          osc.stop(ctx.currentTime + 0.2);
        } catch {
          /* already stopped */
        }
      };
    } catch {
      /* audio unavailable */
    }
  }, [muted]);

  const stop = useCallback(() => {
    stopRef.current?.();
    stopRef.current = null;
  }, []);

  const toggleMute = useCallback(() => {
    setMuted((m) => {
      const next = !m;
      if (next) stop();
      return next;
    });
  }, [stop]);

  return { muted, toggleMute, start, stop };
}
