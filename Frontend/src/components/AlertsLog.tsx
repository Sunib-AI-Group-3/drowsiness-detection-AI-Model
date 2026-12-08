import { AlertOctagon, Trash2, Zap } from 'lucide-react';
import type { Alert } from '@/types';

interface Props {
  alerts: Alert[];
  onClear: () => void;
}

function timeAgo(iso: string) {
  const diff = Date.now() - new Date(iso).getTime();
  const s = Math.floor(diff / 1000);
  if (s < 60) return `${s}s ago`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ago`;
  return `${Math.floor(m / 60)}h ago`;
}

export function AlertsLog({ alerts, onClear }: Props) {
  return (
    <div className="glass flex flex-col overflow-hidden">
      <div className="flex items-center justify-between border-b border-white/10 px-4 py-2.5">
        <div className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-widest text-slate-400">
          <AlertOctagon className="h-3.5 w-3.5" />
          Recent Alerts
        </div>
        {alerts.length > 0 && (
          <button
            onClick={onClear}
            className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-[10px] text-slate-400 transition-colors hover:bg-red-500/15 hover:text-red-300"
          >
            <Trash2 className="h-3 w-3" />
            Clear
          </button>
        )}
      </div>

      <div className="max-h-56 overflow-y-auto">
        {alerts.length === 0 ? (
          <div className="flex flex-col items-center gap-1 px-4 py-8 text-center">
            <Zap className="h-5 w-5 text-slate-600" />
            <p className="text-xs text-slate-500">No alerts triggered yet</p>
            <p className="text-[10px] text-slate-600">HIGH DROWSINESS and MICROSLEEP events appear here</p>
          </div>
        ) : (
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="text-[10px] uppercase tracking-wider text-slate-500">
                <th className="px-4 py-2 font-medium">Time</th>
                <th className="px-4 py-2 font-medium">Type</th>
                <th className="px-4 py-2 text-right font-medium">Duration</th>
                <th className="px-4 py-2 text-right font-medium">Score</th>
              </tr>
            </thead>
            <tbody>
              {alerts.map((a) => {
                const micro = a.type === 'SUSPECTED MICROSLEEP';
                const color = micro ? '#EF4444' : '#F97316';
                return (
                  <tr key={a.id} className="border-t border-white/5 transition-colors hover:bg-white/[0.03]">
                    <td className="mono px-4 py-2 text-slate-400">
                      {new Date(a.created_at).toLocaleTimeString([], { hour12: false })}
                      <span className="ml-2 text-[10px] text-slate-600">{timeAgo(a.created_at)}</span>
                    </td>
                    <td className="px-4 py-2">
                      <span
                        className="rounded-md border px-2 py-0.5 text-[10px] font-semibold"
                        style={{ color, backgroundColor: `${color}1a`, borderColor: `${color}55` }}
                      >
                        {a.type}
                      </span>
                    </td>
                    <td className="mono px-4 py-2 text-right text-slate-300">{a.duration_seconds.toFixed(1)}s</td>
                    <td className="mono px-4 py-2 text-right font-semibold" style={{ color }}>
                      {a.score.toFixed(0)}%
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
