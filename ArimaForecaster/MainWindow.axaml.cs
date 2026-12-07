using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Media;
using Avalonia.Platform.Storage;
using ArimaForecaster.Analysis;
using ArimaForecaster.Controls;

namespace ArimaForecaster;

public partial class MainWindow : Window
{
    private static readonly FilePickerFileType XlsxFileType = new("Книга Excel (*.xlsx)")
    {
        Patterns = new[] { "*.xlsx" },
        MimeTypes = new[] { "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" }
    };

    private static readonly Color OriginalColor = Color.Parse("#8A94A6");
    private static readonly Color SmoothedColor = Color.Parse("#2563EB");
    private static readonly Color ArimaColor = Color.Parse("#EA580C");
    private static readonly IBrush SuccessBrush = new SolidColorBrush(Color.Parse("#1F6F43"));

    private readonly bool _ready;
    private double[]? _years;
    private double[]? _values;
    private string _sourceName = "result";
    private AnalysisResult? _result;

    public MainWindow()
    {
        InitializeComponent();
        _ready = true;
        UpdateSmoothingControls();
        UpdateSplitControls();
        UpdateModelControls();
    }

    private async void OnBrowseClick(object? sender, RoutedEventArgs e)
    {
        var files = await StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            Title = "Выберите xlsx файл с данными «год — число»",
            AllowMultiple = false,
            FileTypeFilter = new[] { XlsxFileType }
        });
        if (files.Count == 0)
        {
            return;
        }

        var file = files[0];
        try
        {
            SetStatus("Чтение файла…", false);
            using var memory = new MemoryStream();
            await using (var stream = await file.OpenReadAsync())
            {
                await stream.CopyToAsync(memory);
            }

            memory.Position = 0;
            var (years, values) = await Task.Run(() => ExcelIO.ReadSeries(memory));
            _years = years;
            _values = values;
            _result = null;
            _sourceName = System.IO.Path.GetFileNameWithoutExtension(file.Name);
            FilePathBox.Text = file.TryGetLocalPath() ?? file.Name;
            DataInfoText.Text = $"Загружено наблюдений: {values.Length} ({Formatting.Year(years[0])}–{Formatting.Year(years[^1])})";
            SaveButton.IsEnabled = false;
            ReportBox.Text = string.Empty;
            ShowRawData();
            UpdateSplitControls();
            SetStatus("Данные загружены. Настройте параметры и нажмите «Рассчитать».", false);
        }
        catch (Exception ex)
        {
            SetStatus("Не удалось прочитать файл: " + ex.Message, true);
        }
    }

    private async void OnRunClick(object? sender, RoutedEventArgs e)
    {
        if (_years is null || _values is null)
        {
            SetStatus("Сначала выберите xlsx файл с данными.", true);
            return;
        }

        var settings = ReadSettings();
        var years = _years;
        var values = _values;
        RunButton.IsEnabled = false;
        SaveButton.IsEnabled = false;
        SetStatus("Идёт расчёт…", false);
        try
        {
            var result = await Task.Run(() => AnalysisPipeline.Run(years, values, settings));
            _result = result;
            ReportBox.Text = ReportBuilder.ToText(result);
            ShowResult(result);
            SaveButton.IsEnabled = true;
            SetStatus($"Готово: {result.Model.Name} {result.Model.Summary}. Сохраните результат в xlsx.", false);
        }
        catch (Exception ex)
        {
            SetStatus("Ошибка расчёта: " + ex.Message, true);
        }
        finally
        {
            RunButton.IsEnabled = true;
        }
    }

    private async void OnSaveClick(object? sender, RoutedEventArgs e)
    {
        if (_result is null)
        {
            return;
        }

        var file = await StorageProvider.SaveFilePickerAsync(new FilePickerSaveOptions
        {
            Title = "Сохранить результат",
            SuggestedFileName = _sourceName + "_arima.xlsx",
            DefaultExtension = "xlsx",
            ShowOverwritePrompt = true,
            FileTypeChoices = new[] { XlsxFileType }
        });
        if (file is null)
        {
            return;
        }

        try
        {
            var result = _result;
            var bytes = await Task.Run(() => ExcelIO.CreateResultWorkbook(result));
            await using (var stream = await file.OpenWriteAsync())
            {
                if (stream.CanSeek)
                {
                    stream.SetLength(0);
                }

                await stream.WriteAsync(bytes);
            }

            SetStatus("Результат сохранён: " + (file.TryGetLocalPath() ?? file.Name), false);
        }
        catch (Exception ex)
        {
            SetStatus("Не удалось сохранить файл: " + ex.Message, true);
        }
    }

    private void OnModelKindChanged(object? sender, SelectionChangedEventArgs e)
    {
        if (_ready)
        {
            UpdateModelControls();
        }
    }

    private ModelKind CurrentModelKind => ModelKindBox.SelectedIndex == 1 ? ModelKind.Perceptron : ModelKind.Arima;

    private void UpdateModelControls()
    {
        bool perceptron = CurrentModelKind == ModelKind.Perceptron;
        ArimaPanel.IsVisible = !perceptron;
        PerceptronPanel.IsVisible = perceptron;
    }

    private void OnSplitModeChanged(object? sender, SelectionChangedEventArgs e)
    {
        if (_ready)
        {
            UpdateSplitControls();
        }
    }

    private void OnTestSizeChanged(object? sender, NumericUpDownValueChangedEventArgs e)
    {
        if (_ready)
        {
            UpdateSplitInfo();
        }
    }

    private void OnAutoSmoothingChanged(object? sender, RoutedEventArgs e)
    {
        if (_ready)
        {
            UpdateSmoothingControls();
        }
    }

    private TestSplitMode CurrentSplitMode => SplitModeBox.SelectedIndex == 1 ? TestSplitMode.Count : TestSplitMode.Percent;

    private void UpdateSplitControls()
    {
        if (CurrentSplitMode == TestSplitMode.Percent)
        {
            TestSizeLabel.Text = "Доля тестовой выборки, %";
            TestSizeBox.Maximum = 90;
        }
        else
        {
            TestSizeLabel.Text = "Число лет в тестовой выборке";
            TestSizeBox.Maximum = _values is null ? 1000 : Math.Max(0, _values.Length - AnalysisPipeline.MinimumTrainSize);
        }

        UpdateSplitInfo();
    }

    private void UpdateSplitInfo()
    {
        double size = (double)(TestSizeBox.Value ?? 0m);
        if (_values is null)
        {
            SplitInfoText.Text = "0 — тестовая выборка не выделяется (test = train).";
            return;
        }

        int total = _values.Length;
        int test = AnalysisPipeline.ComputeTestCount(total, CurrentSplitMode, size);
        int train = total - test;
        string text = test == 0
            ? $"Train = Test = вся выборка ({total} лет)."
            : $"Train: {train} лет ({Formatting.Year(_years![0])}–{Formatting.Year(_years[train - 1])}), Test: {test} лет ({Formatting.Year(_years[train])}–{Formatting.Year(_years[^1])}).";
        if (train < AnalysisPipeline.MinimumTrainSize)
        {
            text += $" Обучающая выборка должна содержать не менее {AnalysisPipeline.MinimumTrainSize} лет.";
        }

        SplitInfoText.Text = text;
    }

    private void UpdateSmoothingControls()
    {
        bool smoothing = ApplySmoothingBox.IsChecked == true;
        bool manual = smoothing && AutoSmoothingBox.IsChecked != true;
        AutoSmoothingBox.IsEnabled = smoothing;
        AlphaBox.IsEnabled = manual;
        BetaBox.IsEnabled = manual;
    }

    private AnalysisSettings ReadSettings() => new()
    {
        SplitMode = CurrentSplitMode,
        TestSize = (double)(TestSizeBox.Value ?? 0m),
        Horizon = (int)(HorizonBox.Value ?? 5m),
        AcfLags = (int)(AcfLagsBox.Value ?? 5m),
        ModelKind = CurrentModelKind,
        MaxP = (int)(MaxPBox.Value ?? 3m),
        MaxD = (int)(MaxDBox.Value ?? 2m),
        MaxQ = (int)(MaxQBox.Value ?? 3m),
        Perceptron = new PerceptronSettings
        {
            Lags = (int)(MlpLagsBox.Value ?? 3m),
            HiddenNeurons = (int)(MlpHiddenBox.Value ?? 4m),
            Epochs = (int)(MlpEpochsBox.Value ?? 3000m),
            LearningRate = (double)(MlpLearningRateBox.Value ?? 0.01m),
            L2 = (double)(MlpL2Box.Value ?? 0.001m),
            Restarts = (int)(MlpRestartsBox.Value ?? 5m),
            Seed = (int)(MlpSeedBox.Value ?? 42m)
        },
        ApplySmoothing = ApplySmoothingBox.IsChecked == true,
        AutoSmoothing = AutoSmoothingBox.IsChecked == true,
        Alpha = (double)(AlphaBox.Value ?? 0.5m),
        Beta = (double)(BetaBox.Value ?? 0.3m)
    };

    private void ShowRawData()
    {
        if (_years is null || _values is null)
        {
            ChartView.Clear();
            return;
        }

        ChartView.SetData(
            new[] { new ChartSeries("Исходные данные", _years, _values, OriginalColor, 1.5, false, true) },
            null,
            Array.Empty<ChartMarker>());
    }

    private void ShowResult(AnalysisResult r)
    {
        var series = new List<ChartSeries>
        {
            new("Исходные данные", r.Years, r.Original, OriginalColor, 1.2, false, true)
        };
        if (r.SmoothingApplied)
        {
            series.Add(new ChartSeries("Сглаженные данные", r.Years, r.Smoothed, SmoothedColor, 2, false, false));
        }

        series.Add(new ChartSeries($"{r.ModelKindName} (одношаговый прогноз)", r.Years, r.Predictions, ArimaColor, 2, false, false));

        ChartBand? band = null;
        if (r.FutureYears.Length > 0)
        {
            var forecastX = new double[r.FutureYears.Length + 1];
            var forecastY = new double[r.FutureYears.Length + 1];
            forecastX[0] = r.Years[^1];
            forecastY[0] = r.Smoothed[^1];
            Array.Copy(r.FutureYears, 0, forecastX, 1, r.FutureYears.Length);
            Array.Copy(r.Forecast.Mean, 0, forecastY, 1, r.FutureYears.Length);
            series.Add(new ChartSeries($"Прогноз на {r.FutureYears.Length} лет", forecastX, forecastY, ArimaColor, 2, true, true));
            band = new ChartBand(r.FutureYears, r.Forecast.Lower, r.Forecast.Upper, ArimaColor);
        }

        var markers = new List<ChartMarker>();
        if (!r.TestEqualsTrain)
        {
            markers.Add(new ChartMarker((r.Years[r.TrainCount - 1] + r.Years[r.TrainCount]) / 2, "test"));
        }

        if (r.FutureYears.Length > 0)
        {
            markers.Add(new ChartMarker(r.Years[^1], "прогноз"));
        }

        ChartView.SetData(series, band, markers);
    }

    private void SetStatus(string message, bool isError)
    {
        StatusText.Text = message;
        StatusText.Foreground = isError ? Brushes.Firebrick : SuccessBrush;
    }
}
