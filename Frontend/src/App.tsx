import { useCallback, useEffect, useState } from 'react';
import { Navbar } from '@/components/Navbar';
import { CameraPanel } from '@/components/CameraPanel';
import { TelemetryStack } from '@/components/TelemetryStack';
import { AlertsLog } from '@/components/AlertsLog';
import { SimDock } from '@/components/SimDock';
import { AmbientGlow } from '@/components/AmbientGlow';
import { useDrowsinessEngine } from '@/hooks/useDrowsinessEngine';
import { useAlarm } from '@/hooks/useAlarm';
import { STATUS_THEMES } from '@/lib/statusTheme';
import { clearAlertHistory, fetchAlertHistory, recordAlert } from '@/lib/alertsClient';
import type { Alert } from '@/types';

export default function App() {
  const [running, setRunning] = useState(true);
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [fullscreen, setFullscreen] = useState(false);

  const alarm = useAlarm();

  const handleAlert = useCallback(
    (a: Omit<Alert, 'id' | 'created_at'>) => {
      void recordAlert(a).then((saved) => {
        setAlerts((prev) => [saved, ...prev.filter((x) => x.id !== saved.id)].slice(0, 50));
      });
      alarm.start();
    },
    [alarm]
  );

  const {
    state,
    mode,
    setMode,
    connected,
    cvOverlay,
    setCvOverlay,
    cameraError,
    retryCamera,
    mediaStream,
    videoElRef,
    scenario,
    setScenario,
  } = useDrowsinessEngine(running, handleAlert);

  // Stop the alarm whenever the driver returns to an alert-free state
  useEffect(() => {
    if (
      !running ||
      state.status === 'AWAKE' ||
      state.status === 'LOOKING AWAY' ||
      state.status === 'LOW DROWSINESS'
    ) {
      alarm.stop();
    }
  }, [running, state.status, alarm]);

  // Load persisted alerts once (Supabase -> Backend SQLite -> localStorage)
  useEffect(() => {
    void fetchAlertHistory().then((data) => {
      setAlerts(data);
    });
  }, []);

  // Track browser fullscreen state
  useEffect(() => {
    const onFsChange = () => setFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener('fullscreenchange', onFsChange);
    return () => document.removeEventListener('fullscreenchange', onFsChange);
  }, []);

  const toggleAppFullscreen = useCallback(() => {
    if (document.fullscreenElement) {
      void document.exitFullscreen();
    } else {
      void document.documentElement.requestFullscreen();
    }
  }, []);

  const clearAlerts = useCallback(() => {
    setAlerts([]);
    void clearAlertHistory();
  }, []);

  const theme = STATUS_THEMES[state.status];
  const danger = state.status === 'SUSPECTED MICROSLEEP';

  return (
    <div className="relative min-h-screen">
      <AmbientGlow glow={theme.glow} danger={danger} />

      <div className="relative z-10 mx-auto flex min-h-screen max-w-[1500px] flex-col gap-4 p-4 pb-24 sm:p-6 sm:pb-28">
        <Navbar
          connected={connected}
          fps={state.fps}
          faces={state.faces}
          darkMode={state.darkMode}
          running={running}
          muted={alarm.muted}
          fullscreen={fullscreen}
          status={state.status}
          mode={mode}
          onSelectMode={setMode}
          onToggleCamera={() => setRunning((r) => !r)}
          onToggleMute={alarm.toggleMute}
          onToggleFullscreen={toggleAppFullscreen}
        />

        <main className="grid flex-1 gap-4 lg:grid-cols-[65%_35%]">
          <CameraPanel
            state={state}
            running={running}
            mode={mode}
            connected={connected}
            cvOverlay={cvOverlay}
            onToggleCvOverlay={() => setCvOverlay((v) => !v)}
            cameraError={cameraError}
            onRetryCamera={() => void retryCamera()}
            onSwitchToSim={() => setMode('SIMULATION')}
            mediaStream={mediaStream}
            videoElRef={videoElRef}
          />
          <TelemetryStack state={state} />
        </main>

        <AlertsLog alerts={alerts} onClear={clearAlerts} />
      </div>

      <SimDock
        mode={mode}
        active={scenario}
        onSelect={setScenario}
        onReturnLive={() => setMode('BROWSER_CAM')}
      />
    </div>
  );
}
