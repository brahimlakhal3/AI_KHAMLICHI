import { HttpClient } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';
import { AiAnalysisResponse, DashboardData } from './models';

@Injectable({ providedIn: 'root' })
export class ApiService {
  private readonly http = inject(HttpClient);
  private readonly baseUrl = '/api';

  getDashboard(): Observable<DashboardData> {
    return this.http.get<DashboardData>(`${this.baseUrl}/dashboard`);
  }

  analyze(question?: string): Observable<AiAnalysisResponse> {
    return this.http.post<AiAnalysisResponse>(`${this.baseUrl}/ai/analysis`, {
      question: question?.trim() || null,
    });
  }
}
