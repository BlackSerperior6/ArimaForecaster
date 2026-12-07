namespace ArimaForecaster.Analysis;

public sealed record FeaturePairH(string First, string Second, double H);

public sealed class FriedmanHResult
{
    public bool Applicable { get; init; }
    public string Note { get; init; } = string.Empty;
    public string[] FeatureNames { get; init; } = Array.Empty<string>();
    public double[] FeatureH { get; init; } = Array.Empty<double>();
    public FeaturePairH[] Pairs { get; init; } = Array.Empty<FeaturePairH>();
    public int Observations { get; init; }

    public double MaxH =>
        FeatureH.Length == 0
            ? double.NaN
            : Math.Max(FeatureH.Max(), Pairs.Length == 0 ? 0 : Pairs.Max(pair => pair.H));
}

public static class FriedmanH
{
    public static FriedmanHResult ComputeForModel(IForecastModel model, double[] y)
    {
        var features = model.BuildFeatures(y);
        var names = features.Names;
        if (names.Length < 2)
        {
            return new FriedmanHResult
            {
                Applicable = false,
                FeatureNames = names,
                Note = names.Length == 0
                    ? "модель не содержит лаговых регрессоров, взаимодействия отсутствуют по построению"
                    : $"модель содержит один регрессор ({names[0]}), для H-статистики нужно не меньше двух"
            };
        }

        if (features.Rows.Length < 3)
        {
            return new FriedmanHResult
            {
                Applicable = false,
                FeatureNames = names,
                Note = "недостаточно наблюдений для оценки частных зависимостей"
            };
        }

        return Compute(model.PredictFromFeatures, features.Rows, names);
    }

    public static FriedmanHResult Compute(Func<double[], double> function, double[][] x, string[] names)
    {
        int n = x.Length;
        int k = names.Length;
        var buffer = new double[k];

        var prediction = new double[n];
        for (int i = 0; i < n; i++)
        {
            prediction[i] = function(x[i]);
        }

        Center(prediction);

        var partial = new double[k][];
        var partialRest = new double[k][];
        for (int j = 0; j < k; j++)
        {
            partial[j] = new double[n];
            partialRest[j] = new double[n];
            for (int i = 0; i < n; i++)
            {
                double sumSingle = 0;
                double sumRest = 0;
                for (int l = 0; l < n; l++)
                {
                    Array.Copy(x[l], buffer, k);
                    buffer[j] = x[i][j];
                    sumSingle += function(buffer);

                    Array.Copy(x[i], buffer, k);
                    buffer[j] = x[l][j];
                    sumRest += function(buffer);
                }

                partial[j][i] = sumSingle / n;
                partialRest[j][i] = sumRest / n;
            }

            Center(partial[j]);
            Center(partialRest[j]);
        }

        double totalVariation = prediction.Sum(v => v * v);
        var featureH = new double[k];
        for (int j = 0; j < k; j++)
        {
            double numerator = 0;
            for (int i = 0; i < n; i++)
            {
                double diff = prediction[i] - partial[j][i] - partialRest[j][i];
                numerator += diff * diff;
            }

            featureH[j] = Ratio(numerator, totalVariation);
        }

        var pairs = new List<FeaturePairH>();
        var partialPair = new double[n];
        for (int a = 0; a < k; a++)
        {
            for (int b = a + 1; b < k; b++)
            {
                for (int i = 0; i < n; i++)
                {
                    double sum = 0;
                    for (int l = 0; l < n; l++)
                    {
                        Array.Copy(x[l], buffer, k);
                        buffer[a] = x[i][a];
                        buffer[b] = x[i][b];
                        sum += function(buffer);
                    }

                    partialPair[i] = sum / n;
                }

                Center(partialPair);
                double numerator = 0;
                double denominator = 0;
                for (int i = 0; i < n; i++)
                {
                    double diff = partialPair[i] - partial[a][i] - partial[b][i];
                    numerator += diff * diff;
                    denominator += partialPair[i] * partialPair[i];
                }

                pairs.Add(new FeaturePairH(names[a], names[b], Ratio(numerator, denominator)));
            }
        }

        return new FriedmanHResult
        {
            Applicable = true,
            FeatureNames = names,
            FeatureH = featureH,
            Pairs = pairs.ToArray(),
            Observations = n,
            Note = "Friedman & Popescu (2008): оценка по частным зависимостям одношагового прогноза модели на обучающей выборке"
        };
    }

    private static void Center(double[] values)
    {
        if (values.Length == 0)
        {
            return;
        }

        double mean = values.Average();
        for (int i = 0; i < values.Length; i++)
        {
            values[i] -= mean;
        }
    }

    private static double Ratio(double numerator, double denominator)
    {
        if (!(denominator > 1e-300))
        {
            return 0;
        }

        double squared = numerator / denominator;
        return squared < 1e-16 ? 0 : Math.Sqrt(squared);
    }
}
