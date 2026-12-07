namespace ArimaForecaster.Analysis;

public static class NelderMead
{
    public static double[] Minimize(Func<double[], double> function, double[] start, double[] steps, int maxIterations = 5000, double tolerance = 1e-12)
    {
        int n = start.Length;
        if (n == 0)
        {
            return Array.Empty<double>();
        }

        var points = new double[n + 1][];
        var values = new double[n + 1];
        for (int i = 0; i <= n; i++)
        {
            points[i] = (double[])start.Clone();
            if (i > 0)
            {
                points[i][i - 1] += steps[i - 1];
            }

            values[i] = Evaluate(function, points[i]);
        }

        var centroid = new double[n];
        for (int iteration = 0; iteration < maxIterations; iteration++)
        {
            Array.Sort(values, points);
            double spread = Math.Abs(values[n] - values[0]);
            if (spread <= tolerance * (Math.Abs(values[0]) + Math.Abs(values[n])) + 1e-300)
            {
                break;
            }

            Array.Clear(centroid);
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    centroid[j] += points[i][j] / n;
                }
            }

            var reflected = Combine(centroid, points[n], -1.0);
            double reflectedValue = Evaluate(function, reflected);
            if (reflectedValue < values[0])
            {
                var expanded = Combine(centroid, points[n], -2.0);
                double expandedValue = Evaluate(function, expanded);
                if (expandedValue < reflectedValue)
                {
                    points[n] = expanded;
                    values[n] = expandedValue;
                }
                else
                {
                    points[n] = reflected;
                    values[n] = reflectedValue;
                }
            }
            else if (reflectedValue < values[n - 1])
            {
                points[n] = reflected;
                values[n] = reflectedValue;
            }
            else
            {
                bool outside = reflectedValue < values[n];
                var contracted = outside ? Combine(centroid, reflected, 0.5) : Combine(centroid, points[n], 0.5);
                double contractedValue = Evaluate(function, contracted);
                if (contractedValue < (outside ? reflectedValue : values[n]))
                {
                    points[n] = contracted;
                    values[n] = contractedValue;
                }
                else
                {
                    for (int i = 1; i <= n; i++)
                    {
                        points[i] = Combine(points[0], points[i], 0.5);
                        values[i] = Evaluate(function, points[i]);
                    }
                }
            }
        }

        int best = 0;
        for (int i = 1; i <= n; i++)
        {
            if (values[i] < values[best])
            {
                best = i;
            }
        }

        return points[best];
    }

    private static double Evaluate(Func<double[], double> function, double[] point)
    {
        double value = function(point);
        return double.IsFinite(value) ? value : double.MaxValue;
    }

    private static double[] Combine(double[] center, double[] point, double factor)
    {
        var result = new double[center.Length];
        for (int i = 0; i < center.Length; i++)
        {
            result[i] = center[i] + factor * (point[i] - center[i]);
        }

        return result;
    }
}
