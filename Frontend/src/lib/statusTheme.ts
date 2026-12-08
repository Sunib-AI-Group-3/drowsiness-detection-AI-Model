import type { DrowsinessStatus } from '@/hooks/useDrowsinessEngine';

export interface StatusTheme {
  glow: string;
  border: string;
  text: string;
  badgeBg: string;
  barFrom: string;
  barTo: string;
  icon: string;
}

export const STATUS_THEMES: Record<DrowsinessStatus, StatusTheme> = {
  AWAKE: {
    glow: '#10B981',
    border: 'border-emerald-500/40',
    text: 'text-emerald-300',
    badgeBg: 'bg-emerald-500/10',
    barFrom: 'from-emerald-400',
    barTo: 'to-teal-500',
    icon: '#10B981',
  },
  'LOW DROWSINESS': {
    glow: '#F59E0B',
    border: 'border-amber-500/40',
    text: 'text-amber-300',
    badgeBg: 'bg-amber-500/10',
    barFrom: 'from-amber-400',
    barTo: 'to-yellow-500',
    icon: '#F59E0B',
  },
  'HIGH DROWSINESS': {
    glow: '#F97316',
    border: 'border-orange-500/50',
    text: 'text-orange-300',
    badgeBg: 'bg-orange-500/10',
    barFrom: 'from-orange-400',
    barTo: 'to-amber-600',
    icon: '#F97316',
  },
  'SUSPECTED MICROSLEEP': {
    glow: '#EF4444',
    border: 'border-red-500/60',
    text: 'text-red-300',
    badgeBg: 'bg-red-500/10',
    barFrom: 'from-red-500',
    barTo: 'to-rose-600',
    icon: '#EF4444',
  },
  'LOOKING AWAY': {
    glow: '#22D3EE',
    border: 'border-cyan-500/40',
    text: 'text-cyan-300',
    badgeBg: 'bg-cyan-500/10',
    barFrom: 'from-cyan-400',
    barTo: 'to-sky-500',
    icon: '#22D3EE',
  },
};
