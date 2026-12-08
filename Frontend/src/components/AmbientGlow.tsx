interface Props {
  glow: string;
  danger: boolean;
}

/** Three large soft ambient orbs whose color follows the active drowsiness status. */
export function AmbientGlow({ glow, danger }: Props) {
  return (
    <div className="pointer-events-none fixed inset-0 overflow-hidden" aria-hidden>
      <div
        className={`animate-drift-a absolute -left-40 -top-40 h-[34rem] w-[34rem] rounded-full opacity-25 blur-[120px] transition-colors duration-1000 ${danger ? 'animate-pulse-danger' : ''}`}
        style={{ backgroundColor: glow }}
      />
      <div
        className="animate-drift-b absolute -bottom-48 -right-40 h-[38rem] w-[38rem] rounded-full opacity-20 blur-[130px] transition-colors duration-1000"
        style={{ backgroundColor: glow }}
      />
      <div
        className="animate-drift-a absolute left-1/3 top-1/2 h-[26rem] w-[26rem] rounded-full opacity-15 blur-[110px] transition-colors duration-1000"
        style={{ backgroundColor: glow }}
      />
    </div>
  );
}
