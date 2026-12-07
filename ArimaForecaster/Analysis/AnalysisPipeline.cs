namespace ArimaForecaster.Analysis;

public enum TestSplitMode
{
    Percent,
    Count
}

public sealed class AnalysisSettings
{
    public TestSplitMode SplitMode { get; init; } = TestSplitMode.Percent;
    public double TestSize { get; init; }
    public int Horizon { get; init; } = 5;
    public int AcfLags { get; init; } = 5;
    public ModelKind ModelKind { get; init; } = ModelKind.Arima;
    public int MaxP { get; init; } = 3;
    public int MaxQ { get; init; } = 3;
    public int MaxD { get; init; } = 2;
    public PerceptronSettings Perceptron { get; init; } = new();
    public bool ApplySmoothing { get; init; } = true;
    public bool AutoSmoothing { get; init; } = true;
    public double Alpha { get; init; } = 0.5;
    public double Beta { get; init; } = 0.3;
}

public sealed class AnalysisResult
{
    public required double[] Years { get; init; }
    public required double[] Original { get; init; }
    public required double[] Smoothed { get; init; }
    public required double[] Predictions { get; init; }
    public required double[] FutureYears { get; init; }
    public required ForecastResult Forecast { get; init; }
    public required int TrainCount { get; init; }
    public required int TestCount { get; init; }
    public required bool TestEqualsTrain { get; init; }
    public required bool SmoothingApplied { get; init; }
    public required double Alpha { get; init; }
    public required double Beta { get; init; }
    public required bool SmoothingOptimized { get; init; }
    public required double SmoothingSse { get; init; }
    public required IForecastModel Model { get; init; }
    public required IReadOnlyList<AdfStep> AdfSteps { get; init; }
    public required int MaxD { get; init; }
    public required TableData SelectionTable { get; init; }
    public required string SelectionCriterion { get; init; }
    public required FriedmanHResult FriedmanH { get; init; }
    public required double DurbinWatson { get; init; }
    public required AcfRow[] Autocorrelation { get; init; }
    public required int RequestedAcfLags { get; init; }
    public required FitMetrics TrainMetrics { get; init; }
    public required FitMetrics TestMetrics { get; init; }
    public required FitMetrics DifferencedMetrics { get; init; }
    public required BreuschPaganResult BreuschPagan { get; init; }
    public required GoldfeldQuandtResult GoldfeldQuandt { get; init; }
    public required int ResidualCount { get; init; }

    public string SeriesName => SmoothingApplied ? "сглаженный ряд" : "исходный ряд";

    public string SeriesNameGenitive => SmoothingApplied ? "сглаженного ряда" : "исходного ряда";

    public string ModelKindName => Model.Kind == ModelKind.Arima ? "ARIMA" : "Перцептрон";

    public bool? HasHeteroscedasticity
    {
        get
        {
            bool bpKnown = double.IsFinite(BreuschPagan.PValue);
            bool gqKnown = double.IsFinite(GoldfeldQuandt.PValue);
            if (!bpKnown && !gqKnown)
            {
                return null;
            }

            return (bpKnown && BreuschPagan.PValue < AnalysisPipeline.Significance)
                   || (gqKnown && GoldfeldQuandt.PValue < AnalysisPipeline.Significance);
        }
    }
}

public static class AnalysisPipeline
{
    public const int MinimumTrainSize = 8;
    public const double Significance = 0.05;

    public static int ComputeTestCount(int total, TestSplitMode mode, double size)
    {
        int count = mode == TestSplitMode.Percent
            ? (int)Math.Round(total * size / 100.0, MidpointRounding.AwayFromZero)
            : (int)Math.Round(size, MidpointRounding.AwayFromZero);
        return Math.Clamp(count, 0, total);
    }

    public static AnalysisResult Run(double[] years, double[] values, AnalysisSettings settings)
    {
        int n = values.Length;
        if (n < MinimumTrainSize)
        {
            throw new InvalidOperationException($"Слишком мало наблюдений: {n}. Нужно не менее {MinimumTrainSize}.");
        }

        int testCount = ComputeTestCount(n, settings.SplitMode, settings.TestSize);
        int trainCount = n - testCount;
        if (trainCount < MinimumTrainSize)
        {
            throw new InvalidOperationException($"В обучающей выборке {trainCount} наблюдений, нужно не менее {MinimumTrainSize}. Уменьшите тестовую выборку.");
        }

        bool testEqualsTrain = testCount == 0;
        int horizon = Math.Max(0, settings.Horizon);

        double alpha = double.NaN;
        double beta = double.NaN;
        double smoothingSse = double.NaN;
        double[] smoothed;
        if (settings.ApplySmoothing)
        {
            if (settings.AutoSmoothing)
            {
                (alpha, beta) = HoltSmoothing.Optimize(values);
            }
            else
            {
                alpha = Math.Clamp(settings.Alpha, 0.001, 0.999);
                beta = Math.Clamp(settings.Beta, 0.001, 0.999);
            }

            smoothed = HoltSmoothing.Smooth(values, alpha, beta);
            smoothingSse = HoltSmoothing.OneStepSse(values, alpha, beta);
        }
        else
        {
            smoothed = (double[])values.Clone();
        }

        var trainSmoothed = smoothed.Take(trainCount).ToArray();
        var (d, adfSteps) = Differencing.SelectOrder(trainSmoothed, settings.MaxD);

        IForecastModel model;
        TableData selectionTable;
        string selectionCriterion;
        if (settings.ModelKind == ModelKind.Perceptron)
        {
            var trained = PerceptronTrainer.Train(trainSmoothed, d, settings.Perceptron);
            model = trained.Model;
            selectionTable = trained.Table;
            selectionCriterion = trained.Criterion;
        }
        else
        {
            var selection = ArimaSelector.Select(trainSmoothed, settings.MaxP, settings.MaxQ, d);
            model = selection.Best;
            selectionTable = selection.ToTable();
            selectionCriterion = selection.Criterion;
        }

        var predictions = model.PredictInSample(smoothed);
        var forecast = model.Forecast(smoothed, horizon);
        double step = YearStep(years);
        var futureYears = Enumerable.Range(1, horizon).Select(k => years[^1] + k * step).ToArray();

        int firstEvaluated = model.FirstEvaluatedIndex;
        var trainIndices = Enumerable.Range(firstEvaluated, Math.Max(0, trainCount - firstEvaluated)).ToArray();
        if (trainIndices.Length < 5)
        {
            throw new InvalidOperationException("Слишком мало наблюдений обучающей выборки, для которых модель строит прогноз. Увеличьте обучающую выборку или уменьшите порядок модели.");
        }

        var testIndices = testEqualsTrain ? trainIndices : Enumerable.Range(trainCount, testCount).ToArray();
        int parameters = model.EffectiveParameters;

        var trainActual = trainIndices.Select(i => smoothed[i]).ToArray();
        var fittedTrain = trainIndices.Select(i => predictions[i]).ToArray();
        var trainResiduals = trainActual.Zip(fittedTrain, (a, p) => a - p).ToArray();

        var trainMetrics = Diagnostics.Metrics(trainActual, fittedTrain, parameters);
        var testMetrics = Diagnostics.Metrics(
            testIndices.Select(i => smoothed[i]).ToArray(),
            testIndices.Select(i => predictions[i]).ToArray(),
            parameters);

        var differencedTrain = Differencing.Apply(trainSmoothed, model.D);
        var differencedActual = trainIndices.Select(i => differencedTrain[i - model.D]).ToArray();
        var differencedPredicted = differencedActual.Select((value, index) => value - trainResiduals[index]).ToArray();
        var differencedMetrics = Diagnostics.Metrics(differencedActual, differencedPredicted, parameters);

        int acfLags = Math.Max(1, Math.Min(settings.AcfLags, Math.Min(trainCount - 1, trainResiduals.Length - 1)));
        var autocorrelation = Diagnostics.AutocorrelationTable(trainSmoothed, trainResiduals, acfLags, model.LjungBoxAdjustment);

        return new AnalysisResult
        {
            Years = years,
            Original = values,
            Smoothed = smoothed,
            Predictions = predictions,
            FutureYears = futureYears,
            Forecast = forecast,
            TrainCount = trainCount,
            TestCount = testCount,
            TestEqualsTrain = testEqualsTrain,
            SmoothingApplied = settings.ApplySmoothing,
            Alpha = alpha,
            Beta = beta,
            SmoothingOptimized = settings.ApplySmoothing && settings.AutoSmoothing,
            SmoothingSse = smoothingSse,
            Model = model,
            AdfSteps = adfSteps,
            MaxD = Math.Max(0, settings.MaxD),
            SelectionTable = selectionTable,
            SelectionCriterion = selectionCriterion,
            FriedmanH = FriedmanH.ComputeForModel(model, trainSmoothed),
            DurbinWatson = Diagnostics.DurbinWatson(trainResiduals),
            Autocorrelation = autocorrelation,
            RequestedAcfLags = settings.AcfLags,
            TrainMetrics = trainMetrics,
            TestMetrics = testMetrics,
            DifferencedMetrics = differencedMetrics,
            BreuschPagan = Diagnostics.BreuschPagan(trainResiduals, fittedTrain),
            GoldfeldQuandt = Diagnostics.GoldfeldQuandt(trainResiduals),
            ResidualCount = trainResiduals.Length
        };
    }

    private static double YearStep(double[] years)
    {
        if (years.Length < 2)
        {
            return 1;
        }

        var differences = years.Zip(years.Skip(1), (a, b) => b - a).OrderBy(v => v).ToArray();
        double median = differences[differences.Length / 2];
        return median > 0 ? median : 1;
    }
}
