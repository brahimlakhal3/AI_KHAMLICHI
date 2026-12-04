import { Component, OnInit, computed, inject, signal } from '@angular/core';
import { ApiService } from '../../core/api.service';
import {
  formatCurrency,
  formatDate,
  formatModelName,
  formatPercent,
} from '../../core/format';
import { AiAnalysisResponse, DashboardData } from '../../core/models';

@Component({
  selector: 'app-analysis',
  templateUrl: './analysis.html',
  styleUrl: './analysis.css',
})
export class AnalysisPage implements OnInit {
  private readonly api = inject(ApiService);

  readonly dashboard = signal<DashboardData | null>(null);
  readonly dashboardLoading = signal(true);
  readonly analysis = signal<AiAnalysisResponse | null>(null);
  readonly loading = signal(false);
  readonly error = signal<string | null>(null);
  readonly question = signal('');
  readonly submittedQuestion = signal<string | null>(null);

  readonly modelLabel = computed(() => {
    const current = this.analysis();
    return current ? formatModelName(current.model) : '';
  });

  ngOnInit(): void {
    this.loadDashboard();
    this.generate();
  }

  loadDashboard(): void {
    this.dashboardLoading.set(true);
    this.api.getDashboard().subscribe({
      next: (data) => {
        this.dashboard.set(data);
        this.dashboardLoading.set(false);
      },
      error: () => {
        this.dashboardLoading.set(false);
      },
    });
  }

  generate(question?: string): void {
    this.loading.set(true);
    this.error.set(null);
    const trimmed = question?.trim() || undefined;
    this.submittedQuestion.set(trimmed ?? null);

    this.api.analyze(trimmed).subscribe({
      next: (result) => {
        this.analysis.set(result);
        this.loading.set(false);
      },
      error: () => {
        this.error.set(
          "L'analyse n'a pas pu être générée. Vérifiez que le serveur Python est lancé sur le port 8000, puis réessayez.",
        );
        this.loading.set(false);
      },
    });
  }

  refreshAll(): void {
    this.loadDashboard();
    this.generate(this.submittedQuestion() ?? undefined);
  }

  submitQuestion(event: Event): void {
    event.preventDefault();
    const value = this.question().trim();
    if (!value) {
      return;
    }
    this.generate(value);
  }

  onQuestionInput(event: Event): void {
    this.question.set((event.target as HTMLInputElement).value);
  }

  money(value: number | null | undefined, compact = true): string {
    return formatCurrency(value, this.dashboard()?.currency ?? 'MAD', compact);
  }

  percent(value: number | null | undefined): string {
    return formatPercent(value, 0);
  }

  date(iso: string | null | undefined): string {
    return formatDate(iso);
  }
}
