import { Component, OnInit, computed, inject, signal } from '@angular/core';
import { RouterLink } from '@angular/router';
import { SalesChartComponent } from '../../components/sales-chart/sales-chart';
import { ApiService } from '../../core/api.service';
import {
  formatCurrency,
  formatDate,
  formatInteger,
  formatMetric,
  formatPercent,
  formatSignedPercent,
} from '../../core/format';
import {
  ClassificationModel,
  DashboardData,
  RegressionModel,
} from '../../core/models';

type ModelTab = 'regression' | 'classification';

@Component({
  selector: 'app-dashboard',
  imports: [RouterLink, SalesChartComponent],
  templateUrl: './dashboard.html',
  styleUrl: './dashboard.css',
})
export class DashboardPage implements OnInit {
  private readonly api = inject(ApiService);

  readonly data = signal<DashboardData | null>(null);
  readonly loading = signal(true);
  readonly error = signal<string | null>(null);
  readonly activeTab = signal<ModelTab>('regression');

  readonly regressionModels = computed<RegressionModel[]>(
    () => this.data()?.regression_models ?? [],
  );
  readonly classificationModels = computed<ClassificationModel[]>(
    () => this.data()?.classification_models ?? [],
  );
  readonly modelCount = computed(
    () => this.regressionModels().length + this.classificationModels().length,
  );

  ngOnInit(): void {
    this.load();
  }

  load(): void {
    this.loading.set(true);
    this.error.set(null);
    this.api.getDashboard().subscribe({
      next: (data) => {
        this.data.set(data);
        this.loading.set(false);
      },
      error: () => {
        this.error.set(
          'Impossible de charger les données. Vérifiez que le serveur Python est lancé sur le port 8000.',
        );
        this.loading.set(false);
      },
    });
  }

  setTab(tab: ModelTab): void {
    this.activeTab.set(tab);
  }

  money(value: number | null | undefined, compact = true): string {
    return formatCurrency(value, this.data()?.currency ?? 'MAD', compact);
  }

  signedPercent(value: number | null | undefined): string {
    return formatSignedPercent(value);
  }

  percent(value: number | null | undefined, digits = 0): string {
    return formatPercent(value, digits);
  }

  metric(value: number | null | undefined, digits = 3): string {
    return formatMetric(value, digits);
  }

  number(value: number | null | undefined): string {
    return formatInteger(value);
  }

  date(iso: string | null | undefined): string {
    return formatDate(iso);
  }

  probabilityValue(value: number | null | undefined): number {
    if (value === null || value === undefined) {
      return 0;
    }
    return Math.max(0, Math.min(100, Math.round(value * 100)));
  }

  probabilityLabel(value: number | null | undefined): string {
    return (value ?? 0) >= 0.5 ? 'Hausse probable' : 'Baisse probable';
  }

  probabilityIcon(value: number | null | undefined): string {
    return (value ?? 0) >= 0.5 ? 'trending_up' : 'trending_down';
  }

  probabilityBadge(value: number | null | undefined): string {
    const probability = this.probabilityValue(value);
    return (value ?? 0) >= 0.5
      ? `Hausse ${probability} %`
      : `Baisse ${100 - probability} %`;
  }

  tone(value: number | null | undefined): 'positive' | 'negative' | 'neutral' {
    if (value === null || value === undefined || value === 0) {
      return 'neutral';
    }
    return value > 0 ? 'positive' : 'negative';
  }

  growthIcon(value: number | null | undefined): string {
    if (value === null || value === undefined || value === 0) {
      return 'remove';
    }
    return value > 0 ? 'arrow_upward' : 'arrow_downward';
  }

  categoryShare(share: number | null | undefined): number {
    return Math.max(0, Math.min(100, (share ?? 0) * 100));
  }
}
