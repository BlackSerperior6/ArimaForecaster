namespace ArimaForecaster.Analysis;

public enum ModelKind
{
    Arima,
    Perceptron
}

public sealed record TableData(string[] Headers, IReadOnlyList<object?[]> Rows, string Note, int HighlightRow = -1);

public sealed record FeatureSet(string[] Names, double[][] Rows);

public sealed record ForecastResult(double[] Mean, double[] Lower, double[] Upper, double[] StandardErrors);

public interface IForecastModel
{
    ModelKind Kind { get; }
    string Name { get; }
    string Summary { get; }
    string PredictionLabel { get; }
    string ShortFormula { get; }
    int D { get; }
    int FirstAvailablePrediction { get; }
    int FirstEvaluatedIndex { get; }
    int EffectiveParameters { get; }
    int LjungBoxAdjustment { get; }
    string IntervalMethod { get; }
    TableData? ParametersTable { get; }
    double[] PredictInSample(double[] y);
    ForecastResult Forecast(double[] y, int horizon);
    FeatureSet BuildFeatures(double[] y);
    double PredictFromFeatures(double[] features);
    IReadOnlyList<ReportEntry> Describe(string section);
}
