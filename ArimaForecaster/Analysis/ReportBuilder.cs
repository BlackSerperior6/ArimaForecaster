using System.Text;

namespace ArimaForecaster.Analysis;

public sealed record ReportEntry(string Section, string Name, object? Value, string Comment = "");

public static class ReportBuilder
{
    public static List<ReportEntry> BuildEntries(AnalysisResult r)
    {
        var list = new List<ReportEntry>();
        var model = r.Model;

        const string data = "Данные и разбиение";
        list.Add(new(data, "Число наблюдений", r.Years.Length));
        list.Add(new(data, "Обучающая выборка (train)",
            $"{r.TrainCount} набл., {Formatting.Year(r.Years[0])}–{Formatting.Year(r.Years[r.TrainCount - 1])}"));
        list.Add(new(data, "Тестовая выборка (test)", r.TestEqualsTrain
            ? $"совпадает с обучающей ({r.TrainCount} набл.)"
            : $"{r.TestCount} набл., {Formatting.Year(r.Years[r.TrainCount])}–{Formatting.Year(r.Years[^1])}"));
        list.Add(new(data, "Горизонт прогноза X, лет", r.FutureYears.Length));

        const string holt = "Двойное экспоненциальное сглаживание (метод Хольта)";
        if (r.SmoothingApplied)
        {
            list.Add(new(holt, "α (сглаживание уровня)", r.Alpha));
            list.Add(new(holt, "β (сглаживание тренда)", r.Beta));
            list.Add(new(holt, "Способ задания α и β", r.SmoothingOptimized
                ? "подобраны по минимуму суммы квадратов одношаговых ошибок на всём датасете"
                : "заданы пользователем"));
            list.Add(new(holt, "SSE одношаговых прогнозов (весь датасет)", r.SmoothingSse));
            list.Add(new(holt, "Область применения", "сглаживание выполняется на всём датасете до разбиения на train / test"));
        }
        else
        {
            list.Add(new(holt, "Сглаживание", "не применялось", "модель и все тесты построены по исходным данным"));
        }

        const string adf = "Порядок интегрирования d (расширенный тест Дики — Фуллера)";
        foreach (var step in r.AdfSteps)
        {
            string label = step.Order == 0 ? "ADF-статистика для Y" : $"ADF-статистика для ∇{Formatting.Superscript(step.Order)}Y";
            var a = step.Result;
            if (a.IsConstant)
            {
                list.Add(new(adf, label, "ряд постоянен", "стационарен"));
            }
            else if (double.IsNaN(a.Statistic))
            {
                list.Add(new(adf, label, "не вычисляется", "считается нестационарным"));
            }
            else
            {
                list.Add(new(adf, label, a.Statistic,
                    $"крит. значения (по Маккиннону): 1% = {Formatting.Number(a.Critical1)}, 5% = {Formatting.Number(a.Critical5)}, 10% = {Formatting.Number(a.Critical10)}; лагов ΔY = {a.Lags}; набл. = {a.Observations} → {(a.IsStationary ? "стационарен" : "нестационарен")} (5%)"));
            }
        }

        list.Add(new(adf, "Гипотезы теста", "H₀: ряд нестационарен (единичный корень); H₁: ряд стационарен",
            "регрессия ΔX(t) = a + γ·X(t−1) + Σδᵢ·ΔX(t−i) + e; статистика — t-отношение для γ; H₀ отвергается, если статистика меньше критического значения (уровень 5%)"));
        list.Add(new(adf, "Критические значения", "формулы Маккиннона (MacKinnon, 2010), вариант теста с константой без тренда",
            "τ(T) = τ∞ + β₁/T + β₂/T² + β₃/T³, где T — число наблюдений в регрессии теста; 1%: −3,43035 − 6,5393/T − 16,786/T² − 79,433/T³; 5%: −2,86154 − 2,8903/T − 4,234/T² − 40,040/T³; 10%: −2,56677 − 1,5384/T − 2,809/T². Распределение статистики отличается от t-распределения, поэтому обычные пороги Стьюдента не применимы"));
        list.Add(new(adf, "Число лагов ΔX", "подбирается по AIC",
            "перебираются 0…⌊12·(n/100)^¼⌋ лагов (правило Швёрта), ограниченные длиной ряда"));
        list.Add(new(adf, "Выбранный порядок d", model.D, $"максимально допустимый d = {r.MaxD}"));

        string modelSection = model.Kind == ModelKind.Arima ? "Модель ARIMA" : "Модель: многослойный перцептрон";
        list.AddRange(model.Describe(modelSection));
        list.Add(new(modelSection, "Критерий выбора", r.SelectionCriterion));

        const string friedman = "H-статистика Фридмана";
        var h = r.FriedmanH;
        if (!h.Applicable)
        {
            list.Add(new(friedman, "H-статистика", "не вычисляется", h.Note));
        }
        else
        {
            for (int j = 0; j < h.FeatureNames.Length; j++)
            {
                list.Add(new(friedman, $"H для {h.FeatureNames[j]} (со всеми остальными)", h.FeatureH[j]));
            }

            foreach (var pair in h.Pairs)
            {
                list.Add(new(friedman, $"H({pair.First}, {pair.Second})", pair.H));
            }

            list.Add(new(friedman, "Максимальная H", h.MaxH, h.Note));
            list.Add(new(friedman, "Вывод", h.MaxH < 0.05
                ? "взаимодействий между регрессорами нет: прогноз модели аддитивен по лагам"
                : "между регрессорами обнаружены взаимодействия"));
        }

        const string dw = "Тест Дарбина — Уотсона (остатки модели на train)";
        list.Add(new(dw, "Статистика DW", r.DurbinWatson, "≈0 — положительная автокорреляция, ≈2 — нет, ≈4 — отрицательная"));
        list.Add(new(dw, "Оценка ρ ≈ 1 − DW/2", 1 - r.DurbinWatson / 2));
        list.Add(new(dw, "Вывод", DurbinWatsonConclusion(r.DurbinWatson)));

        const string autocorrelation = "Автокорреляция ряда r(k)";
        double acfBound = AcfBound(r);
        list.Add(new(autocorrelation, "Число лагов", r.Autocorrelation.Length,
            r.Autocorrelation.Length < r.RequestedAcfLags ? $"запрошено {r.RequestedAcfLags}, ограничено длиной ряда" : string.Empty));
        list.Add(new(autocorrelation, $"Граница значимости ±1.96/√n ({r.SeriesName}, train)", acfBound));
        foreach (var row in r.Autocorrelation)
        {
            list.Add(new(autocorrelation, $"r({row.Lag}): Y(t) и Y(t−{row.Lag})", row.SeriesAcf, AcfSignificance(row.SeriesAcf, acfBound)));
        }

        const string ljungBox = "Тест Льюнга — Бокса (остатки модели на train)";
        list.Add(new(ljungBox, "Гипотезы теста", "H₀: остатки независимы на лагах 1…k (белый шум); H₁: есть автокорреляция",
            r.Model.LjungBoxAdjustment > 0
                ? $"Q(k) = n(n+2)·Σ ρ̂ⱼ²/(n−j), j = 1…k; Q ~ χ² с df = k − p − q = k − {r.Model.LjungBoxAdjustment}"
                : "Q(k) = n(n+2)·Σ ρ̂ⱼ²/(n−j), j = 1…k; Q ~ χ² с df = k (для перцептрона поправка на число параметров не применяется)"));
        foreach (var row in r.Autocorrelation)
        {
            list.Add(new(ljungBox, $"Q({row.Lag}), лаги 1…{row.Lag}", row.LjungBoxQ,
                row.LjungBoxDf > 0
                    ? $"df = {row.LjungBoxDf}, p = {Formatting.Number(row.LjungBoxP)} → {(row.LjungBoxP < AnalysisPipeline.Significance ? "автокорреляция есть" : "автокорреляции нет")}"
                    : "df ≤ 0: при k ≤ p + q тест не применяется"));
        }

        list.Add(new(ljungBox, "Вывод", LjungBoxConclusion(r)));

        const string quality = "Качество модели";
        string trainNote = $"train, {r.TrainMetrics.Count} набл.";
        list.Add(new(quality, "R² (уровни ряда)", r.TrainMetrics.RSquared, trainNote));
        list.Add(new(quality, "Скорректированный R² (уровни ряда)", r.TrainMetrics.AdjustedRSquared, $"{trainNote}, k = {model.EffectiveParameters}"));
        string differencedLabel = model.D == 0 ? "ряд Y" : $"ряд ∇{Formatting.Superscript(model.D)}Y";
        list.Add(new(quality, $"R² ({differencedLabel})", r.DifferencedMetrics.RSquared, "доля объяснённой дисперсии стационарной части"));
        list.Add(new(quality, $"Скорректированный R² ({differencedLabel})", r.DifferencedMetrics.AdjustedRSquared));
        list.Add(new(quality, "RMSE (train)", r.TrainMetrics.Rmse));
        list.Add(new(quality, "MAE (train)", r.TrainMetrics.Mae));
        list.Add(new(quality, "MAPE, % (train)", r.TrainMetrics.Mape));
        string testNote = r.TestEqualsTrain ? "test = train" : $"test, {r.TestMetrics.Count} набл., одношаговые прогнозы";
        list.Add(new(quality, "R² (test)", r.TestMetrics.RSquared, testNote));
        list.Add(new(quality, "Скорректированный R² (test)", r.TestMetrics.AdjustedRSquared, testNote));
        list.Add(new(quality, "RMSE (test)", r.TestMetrics.Rmse, testNote));
        list.Add(new(quality, "MAE (test)", r.TestMetrics.Mae, testNote));
        list.Add(new(quality, "MAPE, % (test)", r.TestMetrics.Mape, testNote));

        const string heteroscedasticity = "Гетероскедастичность (остатки модели на train)";
        list.Add(new(heteroscedasticity, "Тест Бройша — Пагана, LM = n·R²", r.BreuschPagan.Statistic,
            $"регрессия ε² на прогноз модели, df = {r.BreuschPagan.Df}"));
        list.Add(new(heteroscedasticity, "Тест Бройша — Пагана, p-значение", r.BreuschPagan.PValue));
        list.Add(new(heteroscedasticity, "Есть ли гетероскедастичность", HeteroscedasticityVerdict(r), HeteroscedasticityComment(r)));

        const string goldfeld = "Тест Голдфелда — Квандта (остатки модели на train)";
        var gq = r.GoldfeldQuandt;
        list.Add(new(goldfeld, "F-статистика", gq.F, "дисперсия последних наблюдений / дисперсия первых"));
        list.Add(new(goldfeld, "Степени свободы (df1, df2)", $"{gq.Df1}, {gq.Df2}", $"исключено центральных наблюдений: {gq.Dropped}"));
        list.Add(new(goldfeld, "p-значение (двустороннее)", gq.PValue));
        list.Add(new(goldfeld, "Вывод", double.IsNaN(gq.PValue)
            ? "недостаточно данных"
            : gq.PValue < AnalysisPipeline.Significance
                ? "дисперсии подвыборок различаются — гетероскедастичность (5%)"
                : "дисперсии подвыборок не различаются — гомоскедастичность (5%)"));

        return list;
    }

    public static double AcfBound(AnalysisResult r) => 1.96 / Math.Sqrt(r.TrainCount);

    public static string AcfSignificance(double value, double bound) =>
        double.IsNaN(value) ? "н/д" : Math.Abs(value) > bound ? "значима" : "не значима";

    public static string LjungBoxConclusion(AnalysisResult r)
    {
        var tested = r.Autocorrelation.Where(row => row.LjungBoxDf > 0 && double.IsFinite(row.LjungBoxP)).ToList();
        if (tested.Count == 0)
        {
            return "тест не удалось провести: слишком мало лагов относительно числа параметров модели";
        }

        var significant = tested.Where(row => row.LjungBoxP < AnalysisPipeline.Significance).Select(row => row.Lag).ToList();
        if (significant.Count == 0)
        {
            return $"автокорреляции в остатках нет (все p > 0,05 на лагах {tested[0].Lag}…{tested[^1].Lag}): остатки похожи на белый шум, модель учла зависимость в данных";
        }

        return $"в остатках есть автокорреляция (p < 0,05 при k = {string.Join(", ", significant)}): модель учла не всю зависимость в данных, стоит попробовать другую модель";
    }

    public static string DurbinWatsonConclusion(double value)
    {
        if (double.IsNaN(value))
        {
            return "недостаточно данных";
        }

        if (value < 1.5)
        {
            return "есть положительная автокорреляция остатков";
        }

        if (value > 2.5)
        {
            return "есть отрицательная автокорреляция остатков";
        }

        return "автокорреляция остатков первого порядка не выявлена";
    }

    private static string HeteroscedasticityVerdict(AnalysisResult r) => r.HasHeteroscedasticity switch
    {
        true => "Да",
        false => "Нет",
        _ => "не удалось определить"
    };

    private static string HeteroscedasticityComment(AnalysisResult r)
    {
        string Describe(double p) => double.IsNaN(p) ? "н/д" : p < AnalysisPipeline.Significance ? "значим" : "не значим";
        return $"уровень 5%: Бройш — Паган — {Describe(r.BreuschPagan.PValue)}, Голдфелд — Квандт — {Describe(r.GoldfeldQuandt.PValue)}";
    }

    public static string FormatValue(object? value) => value switch
    {
        null => string.Empty,
        double d => Formatting.Number(d),
        int i => i.ToString(Formatting.Invariant),
        string s => s,
        _ => value.ToString() ?? string.Empty
    };

    public static string FormatCell(object? value) => value switch
    {
        double d => Formatting.Number(d),
        _ => FormatValue(value)
    };

    private static void AppendTable(StringBuilder sb, string title, TableData table, int maxRows)
    {
        sb.AppendLine(title);
        var rows = table.Rows.Take(maxRows).Select(row => row.Select(FormatCell).ToArray()).ToList();
        var widths = table.Headers.Select((header, column) =>
            Math.Max(header.Length, rows.Count == 0 ? 0 : rows.Max(row => column < row.Length ? row[column].Length : 0))).ToArray();
        sb.Append("  ").AppendLine(string.Join("   ", table.Headers.Select((header, column) => header.PadRight(widths[column]))));
        foreach (var row in rows)
        {
            sb.Append("  ").AppendLine(string.Join("   ", row.Select((cell, column) => cell.PadRight(widths[column]))).TrimEnd());
        }

        if (table.Rows.Count > maxRows)
        {
            sb.AppendLine($"  … всего строк: {table.Rows.Count}, полная таблица — в xlsx");
        }

        if (!string.IsNullOrEmpty(table.Note))
        {
            sb.Append("  ").AppendLine(table.Note);
        }
    }

    public static string ToText(AnalysisResult r)
    {
        var sb = new StringBuilder();
        string? section = null;
        foreach (var entry in BuildEntries(r))
        {
            if (entry.Section != section)
            {
                if (section is not null)
                {
                    sb.AppendLine();
                }

                sb.Append("■ ").AppendLine(entry.Section);
                section = entry.Section;
            }

            sb.Append("  ").Append(entry.Name).Append(": ").Append(FormatValue(entry.Value));
            if (!string.IsNullOrEmpty(entry.Comment))
            {
                sb.Append("   [").Append(entry.Comment).Append(']');
            }

            sb.AppendLine();
        }

        sb.AppendLine();
        sb.AppendLine($"■ Прогноз на {r.FutureYears.Length} лет после {Formatting.Year(r.Years[^1])}");
        for (int i = 0; i < r.FutureYears.Length; i++)
        {
            sb.AppendLine($"  {Formatting.Year(r.FutureYears[i]),-8}{Formatting.Number(r.Forecast.Mean[i]),14}   95% интервал: [{Formatting.Number(r.Forecast.Lower[i])}; {Formatting.Number(r.Forecast.Upper[i])}]");
        }

        sb.AppendLine();
        AppendTable(sb, r.Model.Kind == ModelKind.Arima ? "■ Рассмотренные модели (по возрастанию AICc)" : "■ Перезапуски обучения перцептрона", r.SelectionTable, 12);
        if (r.Model.ParametersTable is { } parameters)
        {
            sb.AppendLine();
            AppendTable(sb, "■ Параметры модели", parameters, int.MaxValue);
        }

        return sb.ToString();
    }
}
