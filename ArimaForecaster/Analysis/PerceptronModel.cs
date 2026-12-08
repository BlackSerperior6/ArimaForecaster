namespace ArimaForecaster.Analysis;

public sealed class PerceptronSettings
{
    public int Lags { get; init; } = 3;
    public int HiddenNeurons { get; init; } = 4;
    public int Epochs { get; init; } = 3000;
    public double LearningRate { get; init; } = 0.01;
    public double L2 { get; init; } = 0.001;
    public int Restarts { get; init; } = 5;
    public int Seed { get; init; } = 42;
}

public sealed class PerceptronModel : IForecastModel
{
    private const int BootstrapPaths = 1000;

    private readonly double[] _weights;
    private readonly double[] _undifferenceWeights;
    private readonly double[] _residuals;

    internal PerceptronModel(
        int d,
        int lags,
        int hidden,
        double[] weights,
        double mean,
        double scale,
        double[] trainingDifferenced,
        PerceptronSettings settings,
        double trainMse,
        double loss)
    {
        D = d;
        Lags = lags;
        Hidden = hidden;
        _weights = weights;
        Mean = mean;
        Scale = scale;
        Settings = settings;
        TrainMse = trainMse;
        Loss = loss;
        _undifferenceWeights = Differencing.UndifferenceWeights(d);

        var buffer = new double[lags];
        var residuals = new List<double>();
        for (int t = lags; t < trainingDifferenced.Length; t++)
        {
            residuals.Add(trainingDifferenced[t] - PredictDifferenced(trainingDifferenced, t, buffer));
        }

        double residualMean = residuals.Count > 0 ? residuals.Average() : 0;
        _residuals = residuals.Select(r => r - residualMean).ToArray();
    }

    public int D { get; }
    public int Lags { get; }
    public int Hidden { get; }
    public double Mean { get; }
    public double Scale { get; }
    public PerceptronSettings Settings { get; }
    public double TrainMse { get; }
    public double Loss { get; }

    public ModelKind Kind => ModelKind.Perceptron;

    public string Name => $"Перцептрон MLP({Lags}–{Hidden}–1)";

    public string Summary => D == 0 ? "на уровнях ряда (d = 0)" : $"на разностях ряда (d = {D})";

    public string PredictionLabel => "Прогноз перцептрона";

    public string ShortFormula => $"{NetworkFormula}; {Differencing.LevelEquation(D, "Ŵ(t)")}";

    public int FirstAvailablePrediction => D + Lags;

    public int FirstEvaluatedIndex => D + Lags;

    public int EffectiveParameters => WeightCount(Lags, Hidden);

    public int LjungBoxAdjustment => 0;

    public string IntervalMethod => $"бутстреп остатков обучающей выборки, {BootstrapPaths} смоделированных траекторий, перцентили 2,5% и 97,5%";

    private string DifferencedSymbol => D == 0 ? "Y" : D == 1 ? "∇Y" : $"∇{Formatting.Superscript(D)}Y";

    private string NetworkFormula =>
        $"Ŵ(t) = m + s·[b + Σₕ vₕ·tanh(bₕ + Σᵢ wₕᵢ·z(t−i))], h = 1…{Hidden}, i = 1…{Lags}";

    public static int WeightCount(int lags, int hidden) => hidden * lags + 2 * hidden + 1;

    internal static int HiddenBiasOffset(int lags, int hidden) => hidden * lags;

    internal static int OutputWeightOffset(int lags, int hidden) => hidden * lags + hidden;

    internal static int OutputBiasOffset(int lags, int hidden) => hidden * lags + 2 * hidden;

    internal static double Forward(double[] weights, double[] inputs, int lags, int hidden, double[]? activations)
    {
        int hiddenBias = HiddenBiasOffset(lags, hidden);
        int outputWeights = OutputWeightOffset(lags, hidden);
        double output = weights[OutputBiasOffset(lags, hidden)];
        for (int h = 0; h < hidden; h++)
        {
            double sum = weights[hiddenBias + h];
            int row = h * lags;
            for (int i = 0; i < lags; i++)
            {
                sum += weights[row + i] * inputs[i];
            }

            double activation = Math.Tanh(sum);
            if (activations is not null)
            {
                activations[h] = activation;
            }

            output += weights[outputWeights + h] * activation;
        }

        return output;
    }

    private double PredictDifferenced(IReadOnlyList<double> w, int t, double[] buffer)
    {
        for (int i = 0; i < Lags; i++)
        {
            buffer[i] = (w[t - 1 - i] - Mean) / Scale;
        }

        return Mean + Scale * Forward(_weights, buffer, Lags, Hidden, null);
    }

    private double Undifference(double differenced, IReadOnlyList<double> y, int t)
    {
        double value = differenced;
        for (int k = 1; k <= D; k++)
        {
            value += _undifferenceWeights[k - 1] * y[t - k];
        }

        return value;
    }

    public double[] PredictInSample(double[] y)
    {
        var w = Differencing.Apply(y, D);
        var predictions = new double[y.Length];
        Array.Fill(predictions, double.NaN);
        var buffer = new double[Lags];
        for (int t = D + Lags; t < y.Length; t++)
        {
            predictions[t] = Undifference(PredictDifferenced(w, t - D, buffer), y, t);
        }

        return predictions;
    }

    public ForecastResult Forecast(double[] y, int horizon)
    {
        var buffer = new double[Lags];
        var w = Differencing.Apply(y, D);

        var wPath = new List<double>(w);
        var yPath = new List<double>(y);
        var mean = new double[horizon];
        for (int s = 0; s < horizon; s++)
        {
            double next = PredictDifferenced(wPath, wPath.Count, buffer);
            wPath.Add(next);
            double level = Undifference(next, yPath, yPath.Count);
            yPath.Add(level);
            mean[s] = level;
        }

        var lower = new double[horizon];
        var upper = new double[horizon];
        var standardErrors = new double[horizon];
        if (horizon == 0)
        {
            return new ForecastResult(mean, lower, upper, standardErrors);
        }

        if (_residuals.Length == 0)
        {
            Array.Copy(mean, lower, horizon);
            Array.Copy(mean, upper, horizon);
            return new ForecastResult(mean, lower, upper, standardErrors);
        }

        var random = new Random(Settings.Seed + 7919);
        var simulations = new double[horizon][];
        for (int s = 0; s < horizon; s++)
        {
            simulations[s] = new double[BootstrapPaths];
        }

        for (int path = 0; path < BootstrapPaths; path++)
        {
            wPath = new List<double>(w);
            yPath = new List<double>(y);
            for (int s = 0; s < horizon; s++)
            {
                double next = PredictDifferenced(wPath, wPath.Count, buffer) + _residuals[random.Next(_residuals.Length)];
                wPath.Add(next);
                double level = Undifference(next, yPath, yPath.Count);
                yPath.Add(level);
                simulations[s][path] = level;
            }
        }

        for (int s = 0; s < horizon; s++)
        {
            var values = simulations[s];
            Array.Sort(values);
            lower[s] = Percentile(values, 0.025);
            upper[s] = Percentile(values, 0.975);
            double average = values.Average();
            standardErrors[s] = Math.Sqrt(values.Sum(v => (v - average) * (v - average)) / (values.Length - 1));
        }

        return new ForecastResult(mean, lower, upper, standardErrors);
    }

    private static double Percentile(double[] sorted, double probability)
    {
        double position = probability * (sorted.Length - 1);
        int index = (int)Math.Floor(position);
        if (index >= sorted.Length - 1)
        {
            return sorted[^1];
        }

        double fraction = position - index;
        return sorted[index] + fraction * (sorted[index + 1] - sorted[index]);
    }

    public FeatureSet BuildFeatures(double[] y)
    {
        int levelLags = Lags + D;
        var names = Enumerable.Range(1, levelLags).Select(i => $"Y(t−{i})").ToArray();
        var rows = new List<double[]>();
        for (int t = levelLags; t < y.Length; t++)
        {
            var row = new double[levelLags];
            for (int i = 1; i <= levelLags; i++)
            {
                row[i - 1] = y[t - i];
            }

            rows.Add(row);
        }

        return new FeatureSet(names, rows.ToArray());
    }

    public double PredictFromFeatures(double[] features)
    {
        var inputs = new double[Lags];
        for (int i = 1; i <= Lags; i++)
        {
            inputs[i - 1] = (Differencing.DifferenceFromLevelLags(features, i, D) - Mean) / Scale;
        }

        double prediction = Mean + Scale * Forward(_weights, inputs, Lags, Hidden, null);
        for (int k = 1; k <= D; k++)
        {
            prediction += _undifferenceWeights[k - 1] * features[k - 1];
        }

        return prediction;
    }

    public IReadOnlyList<ReportEntry> Describe(string section)
    {
        var list = new List<ReportEntry>
        {
            new(section, "Модель", $"{Name} {Summary}",
                $"{Lags} входов → {Hidden} скрытых нейронов (tanh) → 1 линейный выход"),
            new(section, "Математический вид (сеть)", NetworkFormula,
                "wₕᵢ, bₕ — веса и смещения скрытого слоя; vₕ, b — веса и смещение выхода; значения — на листе «Параметры модели»"),
            new(section, "Зачем сеть работает с разностями (d)",
                D == 0 ? "d = 0: ряд стационарен, разности не берутся" : $"d = {D}: сеть обучается на ряде {DifferencedSymbol}, а не на уровнях Y",
                "порядок d выбран тестом Дики — Фуллера так же, как для ARIMA. Скрытые нейроны используют tanh, значения которой лежат в (−1; 1), поэтому выход сети ограничен: |Ŵ − m − s·b| ≤ s·Σ|vₕ|. Обученная на уровнях ряда с трендом сеть не может выдать значение выше уже виденных и не продлит рост. Изменения ряда после взятия разностей колеблются в привычном для сети диапазоне, а уровень восстанавливается сложением, поэтому прогноз может расти неограниченно. Кроме того, обе модели работают с одним и тем же рядом, что делает сравнение с ARIMA честным"),
            new(section, "Нормировка входов", $"z(t) = (W(t) − m) / s, W(t) = {DifferencedSymbol}(t)"),
            new(section, "Восстановление уровня ряда", Differencing.LevelEquation(D, "Ŵ(t)")),
            new(section, "m (среднее W на train)", Mean),
            new(section, "s (стандартное отклонение W на train)", Scale)
        };

        if (Settings.Lags != Lags)
        {
            list.Add(new(section, "Число входов (лагов)", Lags, $"запрошено {Settings.Lags}, уменьшено из-за длины обучающей выборки"));
        }

        list.Add(new(section, "Число параметров сети", EffectiveParameters));
        list.Add(new(section, "MSE на train (в нормированных единицах)", TrainMse));
        list.Add(new(section, "Функция потерь (MSE + L2-штраф)", Loss));
        list.Add(new(section, "Обучение",
            $"полный пакет, Adam: эпох = {Settings.Epochs}, скорость = {Formatting.Number(Settings.LearningRate)}, L2 = {Formatting.Number(Settings.L2)}, перезапусков = {Math.Max(1, Settings.Restarts)}, seed = {Settings.Seed}"));
        list.Add(new(section, "Интервалы прогноза", IntervalMethod));
        return list;
    }

    public TableData? ParametersTable
    {
        get
        {
            var rows = new List<object?[]>();
            int hiddenBias = HiddenBiasOffset(Lags, Hidden);
            int outputWeights = OutputWeightOffset(Lags, Hidden);
            for (int h = 0; h < Hidden; h++)
            {
                for (int i = 0; i < Lags; i++)
                {
                    rows.Add(new object?[] { $"w{Formatting.Subscript(h + 1)},{Formatting.Subscript(i + 1)}", h + 1, $"z(t−{i + 1})", _weights[h * Lags + i] });
                }

                rows.Add(new object?[] { $"b{Formatting.Subscript(h + 1)}", h + 1, "смещение нейрона", _weights[hiddenBias + h] });
                rows.Add(new object?[] { $"v{Formatting.Subscript(h + 1)}", h + 1, "вес на выходе", _weights[outputWeights + h] });
            }

            rows.Add(new object?[] { "b", "выход", "смещение выхода", _weights[OutputBiasOffset(Lags, Hidden)] });
            return new TableData(
                new[] { "Параметр", "Нейрон", "Связь", "Значение" },
                rows,
                $"{NetworkFormula}; z(t−i) = (W(t−i) − m) / s, m = {Formatting.Number(Mean)}, s = {Formatting.Number(Scale)}, W = {DifferencedSymbol}");
        }
    }
}

public static class PerceptronTrainer
{
    public static (PerceptronModel Model, TableData Table, string Criterion) Train(double[] y, int d, PerceptronSettings settings)
    {
        var w = Differencing.Apply(y, d);
        int m = w.Length;
        int lags = Math.Clamp(settings.Lags, 1, Math.Max(1, m - 6));
        int rowsCount = m - lags;
        if (rowsCount < 5)
        {
            throw new InvalidOperationException("Недостаточно данных для обучения перцептрона. Увеличьте обучающую выборку или уменьшите число входов.");
        }

        int hidden = Math.Max(1, settings.HiddenNeurons);
        int epochs = Math.Max(1, settings.Epochs);
        int restarts = Math.Max(1, settings.Restarts);
        double mean = w.Average();
        double sd = Math.Sqrt(w.Sum(v => (v - mean) * (v - mean)) / m);
        double scale = sd > 1e-12 ? sd : 1;

        var inputs = new double[rowsCount][];
        var targets = new double[rowsCount];
        for (int r = 0; r < rowsCount; r++)
        {
            int t = lags + r;
            inputs[r] = new double[lags];
            for (int i = 0; i < lags; i++)
            {
                inputs[r][i] = (w[t - 1 - i] - mean) / scale;
            }

            targets[r] = (w[t] - mean) / scale;
        }

        double[]? bestWeights = null;
        double bestLoss = double.PositiveInfinity;
        double bestMse = double.NaN;
        int bestIndex = -1;
        var results = new List<(int Seed, double Loss, double Mse)>();
        for (int restart = 0; restart < restarts; restart++)
        {
            int seed = settings.Seed + restart;
            var (weights, loss, mse) = TrainOnce(inputs, targets, lags, hidden, epochs, settings.LearningRate, settings.L2, seed);
            results.Add((seed, loss, mse));
            if (loss < bestLoss)
            {
                bestLoss = loss;
                bestMse = mse;
                bestWeights = weights;
                bestIndex = restart;
            }
        }

        if (bestWeights is null)
        {
            throw new InvalidOperationException("Обучение перцептрона разошлось. Уменьшите скорость обучения.");
        }

        var model = new PerceptronModel(d, lags, hidden, bestWeights, mean, scale, w, settings, bestMse, bestLoss);
        var rows = results
            .Select((item, index) => new object?[] { index + 1, item.Seed, item.Loss, item.Mse, index == bestIndex ? "да" : string.Empty })
            .ToList();
        var table = new TableData(
            new[] { "Перезапуск", "Seed", "Функция потерь", "MSE (норм.)", "Выбран" },
            rows,
            $"Сеть обучалась {restarts} раз с разной случайной инициализацией весов; выбран запуск с минимальной функцией потерь на обучающей выборке. Обучающих примеров: {rowsCount}.",
            bestIndex);
        string criterion = $"лучший из {restarts} перезапусков по функции потерь на train";
        return (model, table, criterion);
    }

    private static (double[] Weights, double Loss, double Mse) TrainOnce(
        double[][] inputs,
        double[] targets,
        int lags,
        int hidden,
        int epochs,
        double learningRate,
        double l2,
        int seed)
    {
        var random = new Random(seed);
        int count = PerceptronModel.WeightCount(lags, hidden);
        int hiddenBias = PerceptronModel.HiddenBiasOffset(lags, hidden);
        int outputWeights = PerceptronModel.OutputWeightOffset(lags, hidden);
        int outputBias = PerceptronModel.OutputBiasOffset(lags, hidden);

        var weights = new double[count];
        double inputLimit = Math.Sqrt(6.0 / (lags + hidden));
        for (int k = 0; k < hidden * lags; k++)
        {
            weights[k] = (random.NextDouble() * 2 - 1) * inputLimit;
        }

        double outputLimit = Math.Sqrt(6.0 / (hidden + 1));
        for (int h = 0; h < hidden; h++)
        {
            weights[outputWeights + h] = (random.NextDouble() * 2 - 1) * outputLimit;
        }

        const double beta1 = 0.9;
        const double beta2 = 0.999;
        const double epsilon = 1e-8;
        var gradient = new double[count];
        var firstMoment = new double[count];
        var secondMoment = new double[count];
        var activations = new double[hidden];
        int n = inputs.Length;

        for (int epoch = 1; epoch <= epochs; epoch++)
        {
            Array.Clear(gradient);
            for (int r = 0; r < n; r++)
            {
                double output = PerceptronModel.Forward(weights, inputs[r], lags, hidden, activations);
                double g = 2 * (output - targets[r]) / n;
                gradient[outputBias] += g;
                for (int h = 0; h < hidden; h++)
                {
                    gradient[outputWeights + h] += g * activations[h];
                    double delta = g * weights[outputWeights + h] * (1 - activations[h] * activations[h]);
                    gradient[hiddenBias + h] += delta;
                    int row = h * lags;
                    for (int i = 0; i < lags; i++)
                    {
                        gradient[row + i] += delta * inputs[r][i];
                    }
                }
            }

            for (int k = 0; k < hidden * lags; k++)
            {
                gradient[k] += 2 * l2 * weights[k];
            }

            for (int h = 0; h < hidden; h++)
            {
                gradient[outputWeights + h] += 2 * l2 * weights[outputWeights + h];
            }

            double correction1 = 1 - Math.Pow(beta1, epoch);
            double correction2 = 1 - Math.Pow(beta2, epoch);
            for (int k = 0; k < count; k++)
            {
                firstMoment[k] = beta1 * firstMoment[k] + (1 - beta1) * gradient[k];
                secondMoment[k] = beta2 * secondMoment[k] + (1 - beta2) * gradient[k] * gradient[k];
                weights[k] -= learningRate * (firstMoment[k] / correction1) / (Math.Sqrt(secondMoment[k] / correction2) + epsilon);
            }
        }

        double sse = 0;
        for (int r = 0; r < n; r++)
        {
            double error = PerceptronModel.Forward(weights, inputs[r], lags, hidden, null) - targets[r];
            sse += error * error;
        }

        double penalty = 0;
        for (int k = 0; k < hidden * lags; k++)
        {
            penalty += weights[k] * weights[k];
        }

        for (int h = 0; h < hidden; h++)
        {
            penalty += weights[outputWeights + h] * weights[outputWeights + h];
        }

        double mse = sse / n;
        double loss = mse + l2 * penalty;
        if (!double.IsFinite(loss) || weights.Any(v => !double.IsFinite(v)))
        {
            return (weights, double.PositiveInfinity, double.NaN);
        }

        return (weights, loss, mse);
    }
}
