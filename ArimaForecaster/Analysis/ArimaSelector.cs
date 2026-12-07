namespace ArimaForecaster.Analysis;

public sealed record ArimaCandidate(int P, int D, int Q, double Aic, double Aicc, double Bic, double Sigma2, bool Selected);

public sealed class ArimaSelection
{
    public required ArimaModel Best { get; init; }
    public required IReadOnlyList<ArimaCandidate> Candidates { get; init; }
    public required int MaxP { get; init; }
    public required int MaxQ { get; init; }

    public string Criterion => $"минимум AICc среди p = 0…{MaxP}, q = 0…{MaxQ}";

    public TableData ToTable()
    {
        var rows = Candidates
            .Select(c => new object?[] { c.P, c.D, c.Q, c.Aicc, c.Aic, c.Bic, c.Sigma2, c.Selected ? "да" : string.Empty })
            .ToList();
        int highlight = -1;
        for (int i = 0; i < Candidates.Count; i++)
        {
            if (Candidates[i].Selected)
            {
                highlight = i;
                break;
            }
        }

        return new TableData(
            new[] { "p", "d", "q", "AICc", "AIC", "BIC", "σ²", "Выбрана" },
            rows,
            "Все модели сравнивались на одной и той же выборке (условие по первым max p наблюдениям); выбранная модель затем переоценена на всех доступных наблюдениях.",
            highlight);
    }
}

public static class ArimaSelector
{
    public static ArimaSelection Select(double[] y, int maxP, int maxQ, int d)
    {
        maxP = Math.Max(0, maxP);
        maxQ = Math.Max(0, maxQ);

        int m = y.Length - d;
        int effectiveMaxP = Math.Min(maxP, Math.Max(0, m / 3));
        int effectiveMaxQ = Math.Min(maxQ, Math.Max(0, m / 3));

        var fitted = new List<ArimaModel>();
        for (int p = 0; p <= effectiveMaxP; p++)
        {
            for (int q = 0; q <= effectiveMaxQ; q++)
            {
                var model = ArimaModel.Fit(y, p, d, q, effectiveMaxP);
                if (model is not null)
                {
                    fitted.Add(model);
                }
            }
        }

        if (fitted.Count == 0)
        {
            throw new InvalidOperationException("Недостаточно данных для построения модели ARIMA. Увеличьте обучающую выборку или уменьшите максимальные порядки модели.");
        }

        static double Score(ArimaModel model) => double.IsFinite(model.Aicc) ? model.Aicc : model.Aic;

        var bestCandidate = fitted.OrderBy(Score).First();
        var best = ArimaModel.Fit(y, bestCandidate.P, d, bestCandidate.Q, bestCandidate.P) ?? bestCandidate;

        var candidates = fitted
            .OrderBy(Score)
            .Select(model => new ArimaCandidate(model.P, model.D, model.Q, model.Aic, model.Aicc, model.Bic, model.Sigma2,
                model.P == best.P && model.Q == best.Q))
            .ToList();

        return new ArimaSelection
        {
            Best = best,
            Candidates = candidates,
            MaxP = effectiveMaxP,
            MaxQ = effectiveMaxQ
        };
    }
}
