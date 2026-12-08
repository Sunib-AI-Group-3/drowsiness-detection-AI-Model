import { CircleCheck, CircleAlert, Skull, ScanEye, EyeOff } from 'lucide-react';
import type { SimScenario } from '@/hooks/useDrowsinessEngine';

interface Props {
  active: SimScenario;
  onSelect: (s: SimScenario) => void;
}

const BUTTONS: { key: SimScenario; label: string; icon: typeof CircleCheck; color: string }[] = [
  { key: 'AWAKE', label: 'Awake', icon: CircleCheck, color: '#10B981' },
  { key: 'LOW', label: 'Low', icon: EyeOff, color: '#F59E0B' },
  { key: 'HIGH', label: 'High', icon: CircleAlert, color: '#F97316' },
  { key: 'MICROSLEEP', label: 'Microsleep', icon: Skull, color: '#EF4444' },
  { key: 'AWAY', label: 'Looking Away', icon: ScanEye, color: '#22D3EE' },
];

export function SimDock({ active, onSelect }: Props) {
  return (
    <div className="glass fixed bottom-4 left-1/2 z-50 flex max-w-[95vw] -translate-x-1/2 items-center gap-1.5 px-2.5 py-2 shadow-2xl shadow-black/50">
      <span className="hidden px-2 text-[10px] font-semibold uppercase tracking-widest text-slate-500 sm:block">
        Simulate
      </span>
      {BUTTONS.map(({ key, label, icon: Icon, color }) => {
        const isActive = active === key;
        return (
          <button
            key={key}
            onClick={() => onSelect(key)}
            className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-medium transition-all duration-200 ${
              isActive ? 'scale-[1.03]' : 'border-white/10 bg-white/[0.03] text-slate-400 hover:bg-white/10 hover:text-slate-200'
            }`}
            style={
              isActive
                ? { color, backgroundColor: `${color}1f`, borderColor: `${color}66`, boxShadow: `0 0 14px ${color}44` }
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
