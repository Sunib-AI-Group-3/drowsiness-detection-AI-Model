import { CircleAlert, CircleCheck, EyeOff, Radio, ScanEye, Skull } from 'lucide-react';
import type { SimScenario } from '@/hooks/useDrowsinessEngine';
import type { EngineMode } from '@/types';

interface Props {
  mode: EngineMode;
  active: SimScenario;
  onSelect: (s: SimScenario) => void;
  onReturnLive: () => void;
}

const BUTTONS: { key: SimScenario; label: string; icon: typeof CircleCheck; color: string }[] = [
  { key: 'AWAKE', label: 'Awake', icon: CircleCheck, color: '#10B981' },
  { key: 'LOW', label: 'Low', icon: EyeOff, color: '#F59E0B' },
  { key: 'HIGH', label: 'High', icon: CircleAlert, color: '#F97316' },
  { key: 'MICROSLEEP', label: 'Microsleep', icon: Skull, color: '#EF4444' },
  { key: 'AWAY', label: 'Looking Away', icon: ScanEye, color: '#22D3EE' },
];

export function SimDock({ mode, active, onSelect, onReturnLive }: Props) {
  const isSim = mode === 'SIMULATION';

  return (
    <div className="glass fixed bottom-4 left-1/2 z-50 flex max-w-[95vw] -translate-x-1/2 items-center gap-1.5 px-2.5 py-2 shadow-2xl shadow-black/50">
      <button
        onClick={onReturnLive}
        title="Use real-time AI webcam inference"
        className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-medium transition-all duration-200 ${
          !isSim
            ? 'border-sky-500/50 bg-sky-500/15 text-sky-300 shadow-[0_0_14px_rgba(56,189,248,0.28)]'
            : 'border-white/10 bg-white/[0.03] text-slate-400 hover:bg-white/10 hover:text-slate-200'
        }`}
      >
        <Radio className="h-3.5 w-3.5" />
        <span className="hidden sm:inline">Live AI</span>
      </button>

      <div className="mx-0.5 h-4 w-px bg-white/10" />

      <span className="hidden px-1.5 text-[10px] font-semibold uppercase tracking-widest text-slate-500 lg:block">
        Simulate
      </span>

      {BUTTONS.map(({ key, label, icon: Icon, color }) => {
        const isActive = isSim && active === key;
        return (
          <button
            key={key}
            onClick={() => onSelect(key)}
            className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-medium transition-all duration-200 ${
              isActive
                ? 'scale-[1.03]'
                : 'border-white/10 bg-white/[0.03] text-slate-400 hover:bg-white/10 hover:text-slate-200'
            }`}
            style={
              isActive
                ? {
                    color,
                    backgroundColor: `${color}1f`,
                    borderColor: `${color}66`,
                    boxShadow: `0 0 14px ${color}44`,
                  }
                : undefined
            }
          >
            <Icon className="h-3.5 w-3.5" />
            <span className="hidden md:inline">{label}</span>
          </button>
        );
      })}
    </div>
  );
}
