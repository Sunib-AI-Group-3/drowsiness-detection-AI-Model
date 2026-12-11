import { createClient, type SupabaseClient } from '@supabase/supabase-js';
import type { Alert } from '@/types';
import { apiUrl } from '@/lib/apiConfig';

const LOCAL_STORAGE_KEY = 'vigilai_alert_history_v1';

const supabaseUrl = (import.meta.env.VITE_SUPABASE_URL as string | undefined)?.trim();
const supabaseAnonKey = (import.meta.env.VITE_SUPABASE_ANON_KEY as string | undefined)?.trim();

const supabase: SupabaseClient | null =
  supabaseUrl && supabaseAnonKey && /^https?:\/\//i.test(supabaseUrl)
    ? createClient(supabaseUrl, supabaseAnonKey)
    : null;

function readLocalAlerts(): Alert[] {
  try {
    const raw = window.localStorage.getItem(LOCAL_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    return Array.isArray(parsed) ? (parsed as Alert[]) : [];
  } catch {
    return [];
  }
}

function writeLocalAlerts(alerts: Alert[]): void {
  try {
    window.localStorage.setItem(LOCAL_STORAGE_KEY, JSON.stringify(alerts.slice(0, 50)));
  } catch {
    /* ignore quota errors */
  }
}

export async function fetchAlertHistory(): Promise<Alert[]> {
  if (supabase) {
    try {
      const { data, error } = await supabase
        .from('alert_history')
        .select('*')
        .order('created_at', { ascending: false })
        .limit(50);
      if (!error && data) {
        const list = data as Alert[];
        writeLocalAlerts(list);
        return list;
      }
    } catch {
      /* fallback below */
    }
  }

  try {
    const res = await fetch(apiUrl('/api/alerts?limit=50'));
    if (res.ok) {
      const data = (await res.json()) as Alert[];
      writeLocalAlerts(data);
      return data;
    }
  } catch {
    /* fallback to localStorage */
  }

  return readLocalAlerts();
}

export async function recordAlert(
  input: Omit<Alert, 'id' | 'created_at'>
): Promise<Alert> {
  const fallbackRecord: Alert = {
    ...input,
    id: crypto.randomUUID(),
    created_at: new Date().toISOString(),
  };

  if (supabase) {
    try {
      const { data, error } = await supabase
        .from('alert_history')
        .insert({
          type: input.type,
          score: input.score,
          duration_seconds: input.duration_seconds,
        })
        .select();
      if (!error && data && data.length > 0) {
        const saved = data[0] as Alert;
        writeLocalAlerts([saved, ...readLocalAlerts()]);
        return saved;
      }
    } catch {
      /* fallback below */
    }
  }

  try {
    const res = await fetch(apiUrl('/api/alerts'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(input),
    });
    if (res.ok) {
      const saved = (await res.json()) as Alert;
      writeLocalAlerts([saved, ...readLocalAlerts()]);
      return saved;
    }
  } catch {
    /* fallback to localStorage */
  }

  writeLocalAlerts([fallbackRecord, ...readLocalAlerts()]);
  return fallbackRecord;
}

export async function clearAlertHistory(): Promise<void> {
  writeLocalAlerts([]);

  if (supabase) {
    try {
      await supabase
        .from('alert_history')
        .delete()
        .neq('id', '00000000-0000-0000-0000-000000000000');
    } catch {
      /* ignore */
    }
  }

  try {
    await fetch(apiUrl('/api/alerts'), { method: 'DELETE' });
  } catch {
    /* ignore */
  }
}
