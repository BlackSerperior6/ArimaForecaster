namespace ArimaForecaster.Analysis;

public sealed record FitMetrics(int Count, double RSquared, double AdjustedRSquared, double Rmse, double Mae, double Mape);

public sealed record AcfRow(int Lag, double SeriesAcf, double SeriesPacf, double ResidualAcf, double LjungBoxQ, int LjungBoxDf, double LjungBoxP);

public sealed record BreuschPaganResult(double Statistic, int Df, double PValue);

public sealed record GoldfeldQuandtResult(double F, int Df1, int Df2, double PValue, int Dropped);

public static class Diagnostics
{
    public static double DurbinWatson(double[] residuals)
    {
        if (residuals.Length < 2)
        {
            return double.NaN;
        }

        double numerator = 0;
        double denominator = residuals[0] * residuals[0];
        for (int t = 1; t < residuals.Length; t++)
        {
            double diff = residuals[t] - residuals[t - 1];
            numerator += diff * diff;
            denominator += residuals[t] * residuals[t];
        }

        return denominator > 0 ? numerator / denominator : double.NaN;
    }

    public static double[] Acf(double[] x, int maxLag)
    {
        int n = x.Length;
        var result = new double[maxLag + 1];
        if (n == 0)
        {
            Array.Fill(result, double.NaN);
            return result;
        }

        double mean = x.Average();
        double c0 = 0;
        for (int t = 0; t < n; t++)
        {
            c0 += (x[t] - mean) * (x[t] - mean);
        }

        if (c0 <= 0)
        {
            Array.Fill(result, double.NaN);
            result[0] = 1;
            return result;
        }

        result[0] = 1;
        for (int k = 1; k <= maxLag; k++)
        {
            double ck = 0;
            for (int t = k; t < n; t++)
            {
                ck += (x[t] - mean) * (x[t - k] - mean);
            }

            result[k] = ck / c0;
        }

        return result;
    }

    public static double[] Pacf(double[] acf, int maxLag)
    {
        var result = new double[maxLag + 1];
        result[0] = 1;
        if (maxLag == 0)
        {
            return result;
        }

        var phi = new double[maxLag + 1];
        var previous = new double[maxLag + 1];
        result[1] = acf[1];
        phi[1] = acf[1];
        for (int k = 2; k <= maxLag; k++)
        {
            Array.Copy(phi, previous, maxLag + 1);
            double numerator = acf[k];
            double denominator = 1;
            for (int j = 1; j < k; j++)
            {
                numerator -= previous[j] * acf[k - j];
                denominator -= previous[j] * acf[j];
            }

            if (Math.Abs(denominator) < 1e-14 || double.IsNaN(denominator))
            {
                for (int r = k; r <= maxLag; r++)
                {
                    result[r] = double.NaN;
                }

                break;
            }

            double pkk = numerator / denominator;
            phi[k] = pkk;
            for (int j = 1; j < k; j++)
            {
                phi[j] = previous[j] - pkk * previous[k - j];
            }

            result[k] = pkk;
        }

        return result;
    }

    public static AcfRow[] AutocorrelationTable(double[] series, double[] residuals, int lags, int fittedParameters)
    {
        var acf = Acf(series, lags);
        var pacf = Pacf(acf, lags);
        var residualAcf = Acf(residuals, lags);
        int n = residuals.Length;
        var rows = new AcfRow[lags];
        double accumulator = 0;
        for (int k = 1; k <= lags; k++)
        {
            accumulator += residualAcf[k] * residualAcf[k] / (n - k);
            double statistic = n * (n + 2.0) * accumulator;
            int df = k - fittedParameters;
            double p = df > 0 && double.IsFinite(statistic) ? SpecialFunctions.ChiSquareSurvival(statistic, df) : double.NaN;
            rows[k - 1] = new AcfRow(k, acf[k], pacf[k], residualAcf[k], statistic, df, p);
        }

        return rows;
    }

    public static BreuschPaganResult BreuschPagan(double[] residuals, double[] fitted)
    {
        int n = residuals.Length;
        if (n < 5 || fitted.Length != n)
        {
            return new BreuschPaganResult(double.NaN, 1, double.NaN);
        }

        var x = new double[n][];
        var y = new double[n];
        for (int i = 0; i < n; i++)
        {
            x[i] = new[] { 1.0, fitted[i] };
            y[i] = residuals[i] * residuals[i];
        }

        var fit = Ols.Fit(x, y);
        if (fit is null)
        {
            return new BreuschPaganResult(double.NaN, 1, double.NaN);
        }

        double statistic = n * fit.RSquared;
        return new BreuschPaganResult(statistic, 1, SpecialFunctions.ChiSquareSurvival(statistic, 1));
    }

    public static GoldfeldQuandtResult GoldfeldQuandt(double[] residuals)
    {
        int n = residuals.Length;
        int dropped = (int)Math.Round(n * 0.2);
        int n1 = (n - dropped) / 2;
        int n2 = n - dropped - n1;
        if (n1 < 3 || n2 < 3)
        {
            return new GoldfeldQuandtResult(double.NaN, n2, n1, double.NaN, dropped);
        }

        double first = 0;
        for (int i = 0; i < n1; i++)
        {
            first += residuals[i] * residuals[i];
        }

        double last = 0;
        for (int i = n - n2; i < n; i++)
        {
            last += residuals[i] * residuals[i];
        }

        if (first <= 0)
        {
            return new GoldfeldQuandtResult(double.NaN, n2, n1, double.NaN, dropped);
        }

        double f = last / n2 / (first / n1);
        double upperTail = SpecialFunctions.FSurvival(f, n2, n1);
        double p = Math.Min(1, 2 * Math.Min(upperTail, 1 - upperTail));
        return new GoldfeldQuandtResult(f, n2, n1, p, dropped);
    }

    public static FitMetrics Metrics(IReadOnlyList<double> actual, IReadOnlyList<double> predicted, int parameters)
    {
        var pairs = actual.Zip(predicted, (a, p) => (Actual: a, Predicted: p))
            .Where(pair => double.IsFinite(pair.Actual) && double.IsFinite(pair.Predicted))
            .ToArray();
        int n = pairs.Length;
        if (n == 0)
        {
            return new FitMetrics(0, double.NaN, double.NaN, double.NaN, double.NaN, double.NaN);
        }

        double mean = pairs.Average(pair => pair.Actual);
        double ssRes = 0;
        double ssTot = 0;
        double absolute = 0;
        double percentage = 0;
        int percentageCount = 0;
        foreach (var (a, p) in pairs)
        {
            double error = a - p;
            ssRes += error * error;
            ssTot += (a - mean) * (a - mean);
            absolute += Math.Abs(error);
            if (Math.Abs(a) > 1e-12)
            {
                percentage += Math.Abs(error / a);
                percentageCount++;
            }
        }

        double r2 = ssTot > 0 ? 1 - ssRes / ssTot : double.NaN;
        double adjusted = n - parameters - 1 > 0 && double.IsFinite(r2)
            ? 1 - (1 - r2) * (n - 1) / (n - parameters - 1)
            : double.NaN;
        return new FitMetrics(
            n,
            r2,
            adjusted,
            Math.Sqrt(ssRes / n),
            absolute / n,
            percentageCount > 0 ? 100.0 * percentage / percentageCount : double.NaN);
    }
}
