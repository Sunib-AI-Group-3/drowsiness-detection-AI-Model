/*
# Create alert history table

1. New Tables
- `alert_history`: stores one row per triggered alert episode (HIGH DROWSINESS or SUSPECTED MICROSLEEP events detected by the monitor).
  - `id` (uuid, primary key) — unique alert identifier.
  - `type` (text, not null) — alert type: "HIGH DROWSINESS" or "SUSPECTED MICROSLEEP".
  - `score` (real, not null) — combined drowsiness score (0-100) at trigger time.
  - `duration_seconds` (real, not null) — episode duration in seconds.
  - `created_at` (timestamptz, default now()) — trigger timestamp.
2. Security
- Enable RLS on `alert_history`.
- Grant SELECT, INSERT, DELETE to `anon` + `authenticated` (single-tenant, no sign-in; data is intentionally shared).
- Policies allow anon + authenticated to read, insert and delete rows (deleting powers the "Clear history" action).
3. Notes
- No user_id: this is a single-tenant demo dashboard with no authentication.
*/

CREATE TABLE IF NOT EXISTS alert_history (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  type text NOT NULL,
  score real NOT NULL,
  duration_seconds real NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE alert_history ENABLE ROW LEVEL SECURITY;

GRANT SELECT, INSERT, DELETE ON alert_history TO anon, authenticated;

DROP POLICY IF EXISTS "Anyone can read alerts" ON alert_history;
CREATE POLICY "Anyone can read alerts"
ON alert_history FOR SELECT
TO anon, authenticated
USING (true);

DROP POLICY IF EXISTS "Anyone can insert alerts" ON alert_history;
CREATE POLICY "Anyone can insert alerts"
ON alert_history FOR INSERT
TO anon, authenticated
WITH CHECK (true);

DROP POLICY IF EXISTS "Anyone can delete alerts" ON alert_history;
CREATE POLICY "Anyone can delete alerts"
ON alert_history FOR DELETE
TO anon, authenticated
USING (true);
