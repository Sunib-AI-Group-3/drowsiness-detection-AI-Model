export type AlertType = 'HIGH DROWSINESS' | 'SUSPECTED MICROSLEEP';

export interface Alert {
  id: string;
  type: AlertType;
  score: number;
  duration_seconds: number;
  created_at: string;
}
