const numberFormatter = new Intl.NumberFormat('fr-FR');

export function formatCurrency(
  value: number | null | undefined,
  currency: string,
  compact = false,
): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return '—';
  }

  if (compact) {
    const absolute = Math.abs(value);
    if (absolute >= 1_000_000) {
      const millions = (value / 1_000_000).toLocaleString('fr-FR', {
        maximumFractionDigits: 1,
      });
      return `${millions} M ${currency}`;
    }
    if (absolute >= 1_000) {
      const thousands = Math.round(value / 1_000).toLocaleString('fr-FR');
      return `${thousands} k ${currency}`;
    }
    return `${numberFormatter.format(Math.round(value))} ${currency}`;
  }

  return new Intl.NumberFormat('fr-FR', {
    style: 'currency',
    currency,
    currencyDisplay: 'code',
    maximumFractionDigits: 0,
  }).format(value);
}

export function formatSignedPercent(
  value: number | null | undefined,
  digits = 1,
): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return '—';
  }
  return `${new Intl.NumberFormat('fr-FR', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
    signDisplay: 'always',
  }).format(value)} %`;
}

export function formatPercent(
  value: number | null | undefined,
  digits = 0,
): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return '—';
  }
  return `${new Intl.NumberFormat('fr-FR', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  }).format(value * 100)} %`;
}

export function formatMetric(
  value: number | null | undefined,
  digits = 3,
): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return '—';
  }
  return new Intl.NumberFormat('fr-FR', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  }).format(value);
}

export function formatInteger(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return '—';
  }
  return numberFormatter.format(value);
}

export function formatDate(iso: string | null | undefined): string {
  if (!iso) {
    return '—';
  }
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return '—';
  }
  return new Intl.DateTimeFormat('fr-FR', {
    dateStyle: 'medium',
    timeStyle: 'short',
  }).format(date);
}

export function formatMonthShort(month: string): string {
  const [year, monthNumber] = month.split('-').map(Number);
  const date = new Date(year, (monthNumber || 1) - 1, 1);
  return new Intl.DateTimeFormat('fr-FR', {
    month: 'short',
    year: '2-digit',
  }).format(date);
}

export function formatAxis(value: number): string {
  if (Math.abs(value) >= 1_000_000) {
    return `${(value / 1_000_000).toLocaleString('fr-FR', {
      maximumFractionDigits: 1,
    })} M`;
  }
  if (Math.abs(value) >= 1_000) {
    return `${Math.round(value / 1_000).toLocaleString('fr-FR')} k`;
  }
  return numberFormatter.format(value);
}

export function formatModelName(model: string): string {
  const labels: Record<string, string> = {
    'gemini-2.5-flash': 'Gemini 2.5 Flash',
    'gemini-2.5-pro': 'Gemini 2.5 Pro',
    'gemini-2.5-flash-lite': 'Gemini 2.5 Flash Lite',
    'gemini-3.5-flash': 'Gemini 3.5 Flash',
    'gemini-3.5-flash-lite': 'Gemini 3.5 Flash Lite',
    'gemini-3.8-flash': 'Gemini 3.8 Flash',
    'Analyse locale': 'Analyse locale',
  };
  return labels[model] ?? model;
}
