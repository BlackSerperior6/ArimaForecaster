namespace ArimaForecaster.Analysis;

public sealed record AdfResult(
    double Statistic,
    double Critical1,
    double Critical5,
    double Critical10,
    int Lags,
    int Observations,
    bool IsStationary,
    bool IsConstant);

public static class AdfTest
{
    public static AdfResult Run(double[] x)
    {
        int n = x.Length;
        double mean = n > 0 ? x.Average() : 0;
        double variance = n > 0 ? x.Sum(v => (v - mean) * (v - mean)) / n : 0;
        if (n > 0 && variance <= 1e-20 * (1 + mean * mean))
        {
            return new AdfResult(double.NaN, double.NaN, double.NaN, double.NaN, 0, n, true, true);
        }

        if (n < 6)
        {
            return new AdfResult(double.NaN, double.NaN, double.NaN, double.NaN, 0, n, false, false);
        }

        var dx = new double[n - 1];
        for (int i = 0; i < dx.Length; i++)
        {
            dx[i] = x[i + 1] - x[i];
        }

        int maxLag = (int)Math.Floor(12 * Math.Pow(n / 100.0, 0.25));
        while (maxLag > 0 && n - 1 - maxLag < maxLag + 2 + 4)
        {
            maxLag--;
        }

        int bestLag = 0;
        double bestAic = double.PositiveInfinity;
        int commonObservations = n - 1 - maxLag;
        for (int lag = 0; lag <= maxLag; lag++)
        {
            var fit = Regress(x, dx, lag, maxLag);
            if (fit is null)
            {
                continue;
            }

            double aic = fit.Rss <= 1e-300
                ? double.NegativeInfinity
                : commonObservations * Math.Log(fit.Rss / commonObservations) + 2 * (lag + 2);
            if (aic < bestAic)
            {
                bestAic = aic;
                bestLag = lag;
            }
        }

        var final = Regress(x, dx, bestLag, bestLag);
        int observations = n - 1 - bestLag;
        double t = observations;
        double c1 = -3.43035 - 6.5393 / t - 16.786 / (t * t) - 79.433 / (t * t * t);
        double c5 = -2.86154 - 2.8903 / t - 4.234 / (t * t) - 40.040 / (t * t * t);
        double c10 = -2.56677 - 1.5384 / t - 2.809 / (t * t);
        if (final is null || !(final.StandardErrors[1] > 0))
        {
            return new AdfResult(double.NaN, c1, c5, c10, bestLag, observations, false, false);
        }

        double statistic = final.Coefficients[1] / final.StandardErrors[1];
        return new AdfResult(statistic, c1, c5, c10, bestLag, observations, statistic < c5, false);
    }

    private static OlsResult? Regress(double[] x, double[] dx, int lag, int sampleLag)
    {
        int n = x.Length;
        var rows = new List<double[]>();
        var target = new List<double>();
        for (int t = sampleLag + 1; t < n; t++)
        {
            var row = new double[2 + lag];
            row[0] = 1;
            row[1] = x[t - 1];
            for (int i = 1; i <= lag; i++)
            {
                row[1 + i] = dx[t - 1 - i];
            }

            rows.Add(row);
            target.Add(dx[t - 1]);
        }

        return Ols.Fit(rows, target);
    }
}
