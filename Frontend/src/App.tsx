import { useCallback, useEffect, useState } from 'react';
import { createClient } from '@supabase/supabase-js';
import { Navbar } from '@/components/Navbar';
import { CameraPanel } from '@/components/CameraPanel';
import { TelemetryStack } from '@/components/TelemetryStack';
import { AlertsLog } from '@/components/AlertsLog';
import { SimDock } from '@/components/SimDock';
import { AmbientGlow } from '@/components/AmbientGlow';
import { useDrowsinessEngine } from '@/hooks/useDrowsinessEngine';
import { useAlarm } from '@/hooks/useAlarm';
import { STATUS_THEMES } from '@/lib/statusTheme';
import type { Alert } from '@/types';

const supabase = createClient(
  import.meta.env.VITE_SUPABASE_URL,
  import.meta.env.VITE_SUPABASE_ANON_KEY
);

export default function App() {
  const [running, setRunning] = useState(true);
  const [alerts, setAlerts] = useState<Alert[]>([]);

  const alarm = useAlarm();

  const handleAlert = useCallback((a: Omit<Alert, 'id' | 'created_at'>) => {
    const record = { ...a, created_at: new Date().toISOString() };
    void supabase
      .from('alert_history')
      .insert({ type: a.type, score: a.score, duration_seconds: a.duration_seconds })
      .select()
      .then(({ data, error }) => {
        if (error || !data || data.length === 0) {
          setAlerts((prev) => [{ ...record, id: crypto.randomUUID() }, ...prev].slice(0, 50));
          return;
        }
        setAlerts((prev) => [{ ...(data[0] as Alert) }, ...prev].slice(0, 50));
      });
    alarm.start();
  }, [alarm]);

  const { state, scenario, setScenario } = useDrowsinessEngine(running, handleAlert);

  // stop the alarm whenever the driver returns to an alert-free state
  useEffect(() => {
    if (state.status === 'AWAKE' || state.status === 'LOOKING AWAY' || state.status === 'LOW DROWSINESS') {
      alarm.stop();
    }
  }, [state.status, alarm]);

  // load persisted alerts once
  useEffect(() => {
    void supabase
      .from('alert_history')
      .select('*')
      .order('created_at', { ascending: false })
      .limit(50)
      .then(({ data }) => {
        if (data) setAlerts(data as Alert[]);
      });
  }, []);

  const clearAlerts = useCallback(() => {
    setAlerts([]);
    void supabase.from('alert_history').delete().neq('id', '00000000-0000-0000-0000-000000000000');
  }, []);

  const theme = STATUS_THEMES[state.status];
  const danger = state.status === 'SUSPECTED MICROSLEEP';

  return (
    <div className="relative min-h-screen">
      <AmbientGlow glow={theme.glow} danger={danger} />

      <div className="relative z-10 mx-auto flex min-h-screen max-w-[1500px] flex-col gap-4 p-4 pb-24 sm:p-6 sm:pb-28">
        <Navbar
          connected={running}
          fps={state.fps}
          faces={state.faces}
          darkMode={state.darkMode}
          running={running}
          muted={alarm.muted}
          fullscreen={false}
          status={state.status}
          onToggleCamera={() => setRunning((r) => !r)}
          onToggleMute={alarm.toggleMute}
          onToggleFullscreen={() => undefined}
        />

        <main className="grid flex-1 gap-4 lg:grid-cols-[65%_35%]">
          <CameraPanel state={state} running={running} />
          <TelemetryStack state={state} />
        </main>

        <AlertsLog alerts={alerts} onClear={clearAlerts} />
      </div>

      <SimDock active={scenario} onSelect={setScenario} />
    </div>
  );
}
