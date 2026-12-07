using System.Text;

namespace ArimaForecaster.Analysis;

public sealed record AdfStep(int Order, AdfResult Result);

public static class Differencing
{
    public static double[] Apply(double[] y, int d)
    {
        var current = y;
        for (int k = 0; k < d; k++)
        {
            if (current.Length < 2)
            {
                return Array.Empty<double>();
            }

            var next = new double[current.Length - 1];
            for (int i = 0; i < next.Length; i++)
            {
                next[i] = current[i + 1] - current[i];
            }

            current = next;
        }

        return current;
    }

    public static double Binomial(int n, int k)
    {
        double result = 1;
        for (int i = 1; i <= k; i++)
        {
            result = result * (n - k + i) / i;
        }

        return result;
    }

    public static double[] UndifferenceWeights(int d)
    {
        var weights = new double[d];
        for (int k = 1; k <= d; k++)
        {
            weights[k - 1] = -Binomial(d, k) * (k % 2 == 0 ? 1 : -1);
        }

        return weights;
    }

    public static double DifferenceFromLevelLags(double[] levelLags, int lag, int d)
    {
        double value = 0;
        for (int k = 0; k <= d; k++)
        {
            value += Binomial(d, k) * (k % 2 == 0 ? 1 : -1) * levelLags[lag + k - 1];
        }

        return value;
    }

    public static string LevelEquation(int d, string differencedSymbol)
    {
        var sb = new StringBuilder("Y(t) = ").Append(differencedSymbol);
        var weights = UndifferenceWeights(d);
        for (int k = 1; k <= d; k++)
        {
            double c = weights[k - 1];
            sb.Append(c < 0 ? " − " : " + ");
            double a = Math.Abs(c);
            if (Math.Abs(a - 1) > 1e-12)
            {
                sb.Append(Formatting.Coefficient(a)).Append('·');
            }

            sb.Append($"Y(t−{k})");
        }

        return sb.ToString();
    }

    public static string DifferencedName(int d) => d == 0 ? "Y(t)" : d == 1 ? "∇Y(t)" : $"∇{Formatting.Superscript(d)}Y(t)";

    public static (int Order, List<AdfStep> Steps) SelectOrder(double[] y, int maxD)
    {
        maxD = Math.Max(0, maxD);
        var steps = new List<AdfStep>();
        int d = 0;
        var series = y;
        while (true)
        {
            var result = AdfTest.Run(series);
            steps.Add(new AdfStep(d, result));
            if (result.IsStationary || d >= maxD || series.Length - 1 < 6)
            {
                break;
            }

            series = Apply(series, 1);
            d++;
        }

        return (d, steps);
    }
}
