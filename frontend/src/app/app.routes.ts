import { Routes } from '@angular/router';

export const routes: Routes = [
  {
    path: '',
    loadComponent: () =>
      import('./pages/dashboard/dashboard').then((module) => module.DashboardPage),
    title: 'Tableau de bord — Verdant',
  },
  {
    path: 'analyse',
    loadComponent: () =>
      import('./pages/analysis/analysis').then((module) => module.AnalysisPage),
    title: 'Analyse IA — Verdant',
  },
  { path: '**', redirectTo: '' },
];
