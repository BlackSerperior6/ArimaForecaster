namespace ArimaForecaster.Analysis;

public static class HoltSmoothing
{
    public static double[] Smooth(double[] y, double alpha, double beta)
    {
        int n = y.Length;
        var level = new double[n];
        if (n == 0)
        {
            return level;
        }

        level[0] = y[0];
        if (n == 1)
        {
            return level;
        }

        double trend = y[1] - y[0];
        for (int t = 1; t < n; t++)
        {
            double previousLevel = level[t - 1];
            level[t] = alpha * y[t] + (1 - alpha) * (previousLevel + trend);
            trend = beta * (level[t] - previousLevel) + (1 - beta) * trend;
        }

        return level;
    }

    public static double OneStepSse(double[] y, double alpha, double beta)
    {
        int n = y.Length;
        if (n < 3)
        {
            return 0;
        }

        double level = y[0];
        double trend = y[1] - y[0];
        double sse = 0;
        for (int t = 1; t < n; t++)
        {
            double forecast = level + trend;
            if (t >= 2)
            {
                double error = y[t] - forecast;
                sse += error * error;
            }

            double previousLevel = level;
            level = alpha * y[t] + (1 - alpha) * forecast;
            trend = beta * (level - previousLevel) + (1 - beta) * trend;
        }

        return sse;
    }

    public static (double Alpha, double Beta) Optimize(double[] y)
    {
        double bestAlpha = 0.5;
        double bestBeta = 0.1;
        double bestSse = double.PositiveInfinity;
        for (int i = 1; i <= 99; i++)
        {
            for (int j = 1; j <= 99; j++)
            {
                double alpha = i / 100.0;
                double beta = j / 100.0;
                double sse = OneStepSse(y, alpha, beta);
                if (sse < bestSse)
                {
                    bestSse = sse;
                    bestAlpha = alpha;
                    bestBeta = beta;
                }
            }
        }

        double Objective(double[] u) => OneStepSse(y, Logistic(u[0]), Logistic(u[1]));
        var refined = NelderMead.Minimize(Objective, new[] { Logit(bestAlpha), Logit(bestBeta) }, new[] { 0.1, 0.1 }, 2000);
        double refinedAlpha = Math.Clamp(Logistic(refined[0]), 0.001, 0.999);
        double refinedBeta = Math.Clamp(Logistic(refined[1]), 0.001, 0.999);
        if (OneStepSse(y, refinedAlpha, refinedBeta) < bestSse)
        {
            return (refinedAlpha, refinedBeta);
        }

        return (bestAlpha, bestBeta);
    }

    private static double Logistic(double u) => 1.0 / (1.0 + Math.Exp(-u));

    private static double Logit(double p) => Math.Log(p / (1 - p));
}
