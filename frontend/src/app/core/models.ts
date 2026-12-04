export interface PeriodInfo {
  month: string;
  label: string;
}

export interface ForecastInfo {
  month: string;
  label: string;
  value: number;
  low: number;
  high: number;
}

export interface BestMonthInfo {
  month: string;
  label: string;
  revenue: number;
}

export interface SelectedModelInfo {
  name: string;
  family: string;
  r2: number | null;
  mae: number | null;
  rmse: number | null;
}

export interface Kpis {
  total_revenue_12m: number;
  total_revenue_previous_12m: number;
  total_revenue_growth_pct: number;
  avg_monthly_revenue_12m: number;
  best_month: BestMonthInfo;
  last_month: BestMonthInfo;
  last_month_growth_pct: number;
  current_forecast: ForecastInfo;
  next_forecast: ForecastInfo;
  next_forecast_growth_pct: number;
  growth_probability: number;
  growth_probability_current: number;
  model: SelectedModelInfo;
}

export interface SeriesPoint {
  month: string;
  label: string;
  revenue: number;
  orders: number | null;
  is_forecast: boolean;
  low: number | null;
  high: number | null;
}

export interface CategoryPoint {
  name: string;
  revenue: number;
  share: number;
  growth_pct: number;
}

export interface RegressionModel {
  name: string;
  family: string;
  r2: number | null;
  mae: number | null;
  rmse: number | null;
  is_best: boolean;
}

export interface ClassificationModel {
  name: string;
  family: string;
  accuracy: number | null;
  precision: number | null;
  recall: number | null;
  f1: number | null;
  is_best: boolean;
}

export interface RecentMonth {
  month: string;
  label: string;
  revenue: number;
  orders: number;
  growth_pct: number;
}

export interface Insights {
  summary: string;
  trend: string;
  seasonality: string;
  top_category: string;
  forecast_note: string;
}

export interface DashboardData {
  generated_at: string;
  currency: string;
  period: {
    last_actual: PeriodInfo;
    current: PeriodInfo;
    next: PeriodInfo;
  };
  dataset: {
    months: number;
    train: number;
    test: number;
    categories: number;
  };
  kpis: Kpis;
  series: SeriesPoint[];
  categories: CategoryPoint[];
  recent_months: RecentMonth[];
  regression_models: RegressionModel[];
  classification_models: ClassificationModel[];
  insights: Insights;
}

export interface AiAnalysisContent {
  summary: string;
  trends: string[];
  risks: string[];
  recommendations: string[];
}

export interface AiAnalysisResponse {
  source: 'gemini' | 'local';
  model: string;
  requested_model: string;
  generated_at: string;
  analysis: AiAnalysisContent;
  note: string | null;
  question: string | null;
}
