import {
  Component,
  DestroyRef,
  ElementRef,
  afterNextRender,
  computed,
  inject,
  input,
  signal,
} from '@angular/core';
import { SeriesPoint } from '../../core/models';
import {
  formatAxis,
  formatCurrency,
  formatMonthShort,
} from '../../core/format';

interface ChartPoint {
  index: number;
  month: string;
  label: string;
  revenue: number;
  is_forecast: boolean;
  low: number | null;
  high: number | null;
  x: number;
  y: number;
}

interface AxisLabel {
  index: number;
  x: number;
  text: string;
  anchor: 'start' | 'middle' | 'end';
}

interface YTick {
  value: number;
  y: number;
  label: string;
}

interface ChartModel {
  hasData: boolean;
  width: number;
  height: number;
  padLeft: number;
  padRight: number;
  padTop: number;
  padBottom: number;
  points: ChartPoint[];
  actualPath: string;
  areaPath: string;
  forecastPath: string;
  bandPath: string;
  labels: AxisLabel[];
  yTicks: YTick[];
  lastActual: ChartPoint | null;
  forecastDots: ChartPoint[];
  x: (index: number) => number;
  y: (value: number) => number;
}

interface HoverPoint extends ChartPoint {
  leftPct: number;
  topPct: number;
}

function niceStep(value: number): number {
  if (value <= 0) {
    return 1;
  }
  const exponent = Math.floor(Math.log10(value));
  const fraction = value / 10 ** exponent;
  let niceFraction = 10;
  if (fraction <= 1) {
    niceFraction = 1;
  } else if (fraction <= 2) {
    niceFraction = 2;
  } else if (fraction <= 5) {
    niceFraction = 5;
  }
  return niceFraction * 10 ** exponent;
}

@Component({
  selector: 'app-sales-chart',
  templateUrl: './sales-chart.html',
  styleUrl: './sales-chart.css',
})
export class SalesChartComponent {
  readonly series = input.required<SeriesPoint[]>();
  readonly currency = input<string>('MAD');

  private readonly host = inject(ElementRef<HTMLElement>);
  private readonly destroyRef = inject(DestroyRef);
  private readonly width = signal(920);

  readonly hoverIndex = signal<number | null>(null);

  readonly chart = computed<ChartModel>(() => {
    const source = this.series();
    const width = this.width();
    const height = width < 600 ? 290 : 360;
    const padLeft = width < 600 ? 56 : 68;
    const padRight = width < 600 ? 14 : 24;
    const padTop = 18;
    const padBottom = 42;

    const emptyModel: ChartModel = {
      hasData: false,
      width,
      height,
      padLeft,
      padRight,
      padTop,
      padBottom,
      points: [],
      actualPath: '',
      areaPath: '',
      forecastPath: '',
      bandPath: '',
      labels: [],
      yTicks: [],
      lastActual: null,
      forecastDots: [],
      x: () => 0,
      y: () => 0,
    };

    if (source.length === 0) {
      return emptyModel;
    }

    const plotWidth = Math.max(1, width - padLeft - padRight);
    const plotHeight = Math.max(1, height - padTop - padBottom);

    const values = source.flatMap((point) => [
      point.revenue,
      point.low ?? point.revenue,
      point.high ?? point.revenue,
    ]);
    let minimum = Math.min(...values);
    let maximum = Math.max(...values);
    const span = maximum - minimum || 1;
    minimum = Math.max(0, minimum - span * 0.12);
    maximum += span * 0.12;

    const step = niceStep((maximum - minimum) / 5);
    minimum = Math.floor(minimum / step) * step;
    maximum = Math.ceil(maximum / step) * step;
    const tickCount = Math.max(2, Math.round((maximum - minimum) / step));

    const x = (index: number): number =>
      padLeft +
      (source.length > 1 ? index / (source.length - 1) : 0.5) * plotWidth;
    const y = (value: number): number =>
      padTop +
      (1 - (value - minimum) / Math.max(1, maximum - minimum)) * plotHeight;

    const points: ChartPoint[] = source.map((point, index) => ({
      index,
      month: point.month,
      label: point.label,
      revenue: point.revenue,
      is_forecast: point.is_forecast,
      low: point.low,
      high: point.high,
      x: x(index),
      y: y(point.revenue),
    }));

    const actualCount = source.filter((point) => !point.is_forecast).length;
    const lastActualIndex = actualCount - 1;
    const forecastPoints = points.filter((point) => point.is_forecast);

    const actualPath = points
      .slice(0, actualCount)
      .map(
        (point, index) =>
          `${index === 0 ? 'M' : 'L'} ${point.x.toFixed(2)} ${point.y.toFixed(2)}`,
      )
      .join(' ');

    const areaPath =
      actualCount > 0
        ? `${actualPath} L ${x(lastActualIndex).toFixed(2)} ${y(minimum).toFixed(
            2,
          )} L ${x(0).toFixed(2)} ${y(minimum).toFixed(2)} Z`
        : '';

    const forecastLinePoints =
      lastActualIndex >= 0 ? [points[lastActualIndex], ...forecastPoints] : [];
    const forecastPath = forecastLinePoints
      .map(
        (point, index) =>
          `${index === 0 ? 'M' : 'L'} ${point.x.toFixed(2)} ${point.y.toFixed(2)}`,
      )
      .join(' ');

    const bandTop = forecastLinePoints.map(
      (point) =>
        `${point.x.toFixed(2)} ${y(point.high ?? point.revenue).toFixed(2)}`,
    );
    const bandBottom = forecastLinePoints
      .map((point) => ({
        x: point.x,
        y: y(point.low ?? point.revenue),
      }))
      .reverse();
    const bandPath =
      bandTop.length > 1
        ? `M ${bandTop.join(' L ')} L ${bandBottom
            .map((point) => `${point.x.toFixed(2)} ${point.y.toFixed(2)}`)
            .join(' L ')} Z`
        : '';

    const labelStep = Math.max(
      1,
      Math.ceil(source.length / Math.max(3, Math.floor(plotWidth / 76))),
    );
    const labelIndices: number[] = [];
    for (let index = 0; index < source.length; index += labelStep) {
      labelIndices.push(index);
    }
    if (!labelIndices.includes(source.length - 1)) {
      labelIndices.push(source.length - 1);
    }

    const labels: AxisLabel[] = labelIndices.map((index) => ({
      index,
      x: x(index),
      text: formatMonthShort(source[index].month),
      anchor:
        index === 0
          ? 'start'
          : index === source.length - 1
            ? 'end'
            : 'middle',
    }));

    const yTicks: YTick[] = Array.from({ length: tickCount + 1 }, (_, index) => {
      const value = minimum + index * step;
      return {
        value,
        y: y(value),
        label: formatAxis(value),
      };
    });

    return {
      hasData: true,
      width,
      height,
      padLeft,
      padRight,
      padTop,
      padBottom,
      points,
      actualPath,
      areaPath,
      forecastPath,
      bandPath,
      labels,
      yTicks,
      lastActual: points[lastActualIndex] ?? null,
      forecastDots: forecastPoints,
      x,
      y,
    };
  });

  readonly hoverPoint = computed<HoverPoint | null>(() => {
    const index = this.hoverIndex();
    const chart = this.chart();
    if (index === null || !chart.hasData) {
      return null;
    }
    const point = chart.points[index];
    if (!point) {
      return null;
    }
    const leftPct = Math.min(
      92,
      Math.max(8, (point.x / chart.width) * 100),
    );
    const topPct = Math.max(
      14,
      Math.min(86, (point.y / chart.height) * 100),
    );
    return { ...point, leftPct, topPct };
  });

  readonly ariaLabel = computed(() => {
    const chart = this.chart();
    if (!chart.hasData || !chart.lastActual) {
      return 'Aucune donnée de ventes disponible.';
    }
    const lastForecast = chart.forecastDots.at(-1);
    const forecastText = lastForecast
      ? ` Prévision la plus lointaine : ${this.money(lastForecast.revenue)}.`
      : '';
    return `Évolution des ventes sur ${chart.points.length} mois. Dernière vente réelle : ${this.money(
      chart.lastActual.revenue,
    )}.${forecastText}`;
  });

  constructor() {
    afterNextRender(() => {
      const element = this.host.nativeElement;
      const observer = new ResizeObserver((entries) => {
        const nextWidth = entries[0]?.contentRect.width ?? element.clientWidth;
        this.width.set(Math.max(320, Math.floor(nextWidth)));
      });
      observer.observe(element);
      this.width.set(
        Math.max(320, Math.floor(element.getBoundingClientRect().width)),
      );
      this.destroyRef.onDestroy(() => observer.disconnect());
    });
  }

  onPointerMove(event: PointerEvent): void {
    const chart = this.chart();
    if (!chart.hasData) {
      return;
    }
    const svg = event.currentTarget as SVGSVGElement;
    const rect = svg.getBoundingClientRect();
    if (rect.width === 0) {
      return;
    }
    const xInSvg = ((event.clientX - rect.left) / rect.width) * chart.width;
    const rawIndex =
      ((xInSvg - chart.padLeft) / Math.max(1, chart.width - chart.padLeft - chart.padRight)) *
      (chart.points.length - 1);
    const index = Math.max(
      0,
      Math.min(chart.points.length - 1, Math.round(rawIndex)),
    );
    this.hoverIndex.set(index);
  }

  onPointerLeave(): void {
    this.hoverIndex.set(null);
  }

  money(value: number | null | undefined): string {
    return formatCurrency(value, this.currency(), false);
  }
}
