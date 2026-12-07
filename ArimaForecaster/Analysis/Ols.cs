namespace ArimaForecaster.Analysis;

public sealed class OlsResult
{
    public required double[] Coefficients { get; init; }
    public required double[] StandardErrors { get; init; }
    public required double Rss { get; init; }
    public required double RSquared { get; init; }
    public required int Observations { get; init; }
}

public static class Ols
{
    public static OlsResult? Fit(IReadOnlyList<double[]> x, IReadOnlyList<double> y)
    {
        int n = y.Count;
        if (n == 0 || x.Count != n)
        {
            return null;
        }

        int k = x[0].Length;
        if (n <= k)
        {
            return null;
        }

        var xtx = new double[k, k];
        var xty = new double[k];
        for (int i = 0; i < n; i++)
        {
            var row = x[i];
            for (int a = 0; a < k; a++)
            {
                xty[a] += row[a] * y[i];
                for (int b = 0; b < k; b++)
                {
                    xtx[a, b] += row[a] * row[b];
                }
            }
        }

        var inverse = Invert(xtx);
        if (inverse is null)
        {
            return null;
        }

        var beta = new double[k];
        for (int a = 0; a < k; a++)
        {
            for (int b = 0; b < k; b++)
            {
                beta[a] += inverse[a, b] * xty[b];
            }
        }

        double mean = y.Average();
        double rss = 0;
        double tss = 0;
        for (int i = 0; i < n; i++)
        {
            double fitted = 0;
            for (int a = 0; a < k; a++)
            {
                fitted += beta[a] * x[i][a];
            }

            double residual = y[i] - fitted;
            rss += residual * residual;
            tss += (y[i] - mean) * (y[i] - mean);
        }

        double sigma2 = rss / (n - k);
        var standardErrors = new double[k];
        for (int a = 0; a < k; a++)
        {
            standardErrors[a] = Math.Sqrt(Math.Max(0, sigma2 * inverse[a, a]));
        }

        return new OlsResult
        {
            Coefficients = beta,
            StandardErrors = standardErrors,
            Rss = rss,
            RSquared = tss > 0 ? 1 - rss / tss : 0,
            Observations = n
        };
    }

    public static double[,]? Invert(double[,] matrix)
    {
        int n = matrix.GetLength(0);
        var a = new double[n, 2 * n];
        double scale = 0;
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                a[i, j] = matrix[i, j];
                scale = Math.Max(scale, Math.Abs(matrix[i, j]));
            }

            a[i, n + i] = 1;
        }

        if (scale == 0 || !double.IsFinite(scale))
        {
            return null;
        }

        for (int column = 0; column < n; column++)
        {
            int pivot = column;
            for (int r = column + 1; r < n; r++)
            {
                if (Math.Abs(a[r, column]) > Math.Abs(a[pivot, column]))
                {
                    pivot = r;
                }
            }

            if (Math.Abs(a[pivot, column]) < 1e-14 * scale)
            {
                return null;
            }

            if (pivot != column)
            {
                for (int j = 0; j < 2 * n; j++)
                {
                    (a[column, j], a[pivot, j]) = (a[pivot, j], a[column, j]);
                }
            }

            double divisor = a[column, column];
            for (int j = 0; j < 2 * n; j++)
            {
                a[column, j] /= divisor;
            }

            for (int r = 0; r < n; r++)
            {
                if (r == column)
                {
                    continue;
                }

                double factor = a[r, column];
                if (factor == 0)
                {
                    continue;
                }

                for (int j = 0; j < 2 * n; j++)
                {
                    a[r, j] -= factor * a[column, j];
                }
            }
        }

        var result = new double[n, n];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                result[i, j] = a[i, n + j];
            }
        }

        return result;
    }
}
