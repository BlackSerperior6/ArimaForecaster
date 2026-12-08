using System.Globalization;
using ClosedXML.Excel;

namespace ArimaForecaster.Analysis;

public static class ExcelIO
{
    private static readonly XLColor HeaderFill = XLColor.FromHtml("#DCE6F1");
    private static readonly XLColor SectionFill = XLColor.FromHtml("#EEF2F7");
    private static readonly XLColor ForecastFill = XLColor.FromHtml("#FFF4E5");

    public static (double[] Years, double[] Values) ReadSeries(Stream stream)
    {
        using var workbook = new XLWorkbook(stream);
        var sheet = workbook.Worksheets.FirstOrDefault() ?? throw new InvalidDataException("В файле нет листов.");
        var used = sheet.RangeUsed() ?? throw new InvalidDataException("Первый лист файла пуст.");
        int firstRow = used.FirstRow().RowNumber();
        int lastRow = used.LastRow().RowNumber();

        var data = new List<(double Year, double Value)>();
        for (int row = firstRow; row <= lastRow; row++)
        {
            if (TryGetNumber(sheet.Cell(row, 1), out double year) && TryGetNumber(sheet.Cell(row, 2), out double value))
            {
                data.Add((year, value));
            }
        }

        if (data.Count == 0)
        {
            throw new InvalidDataException("В столбцах A и B первого листа не найдено ни одной строки с числовыми значениями.");
        }

        data.Sort((a, b) => a.Year.CompareTo(b.Year));
        for (int i = 1; i < data.Count; i++)
        {
            if (data[i].Year == data[i - 1].Year)
            {
                throw new InvalidDataException($"Год {Formatting.Year(data[i].Year)} встречается в файле несколько раз.");
            }
        }

        return (data.Select(item => item.Year).ToArray(), data.Select(item => item.Value).ToArray());
    }

    private static bool TryGetNumber(IXLCell cell, out double number)
    {
        number = 0;
        try
        {
            var value = cell.Value;
            if (value.IsNumber)
            {
                number = value.GetNumber();
                return double.IsFinite(number);
            }

            if (value.IsDateTime)
            {
                number = value.GetDateTime().Year;
                return true;
            }

            if (value.IsText)
            {
                string text = value.GetText().Trim().Replace(" ", string.Empty).Replace(" ", string.Empty).Replace(',', '.');
                return double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out number) && double.IsFinite(number);
            }
        }
        catch (Exception)
        {
            return false;
        }

        return false;
    }

    public static byte[] CreateResultWorkbook(AnalysisResult result)
    {
        using var workbook = new XLWorkbook();
        WriteDataSheet(workbook.Worksheets.Add("Данные"), result);
        WriteTestsSheet(workbook.Worksheets.Add("Результаты тестов"), result);
        WriteAutocorrelationSheet(workbook.Worksheets.Add("Автокорреляция"), result);
        WriteTableSheet(workbook.Worksheets.Add("Подбор модели"), result.SelectionTable);
        if (result.Model.ParametersTable is { } parameters)
        {
            WriteTableSheet(workbook.Worksheets.Add("Параметры модели"), parameters);
        }
        using var memory = new MemoryStream();
        workbook.SaveAs(memory);
        return memory.ToArray();
    }

    private static void WriteDataSheet(IXLWorksheet sheet, AnalysisResult r)
    {
        int shift = r.SmoothingApplied ? 1 : 0;
        int predictionColumn = 3 + shift;
        int lowerColumn = 4 + shift;
        int upperColumn = 5 + shift;
        int sampleColumn = 6 + shift;
        var headers = new List<string> { "Год", "Исходные данные" };
        if (r.SmoothingApplied)
        {
            headers.Add("Сглаженные данные");
        }

        headers.AddRange(new[] { r.Model.PredictionLabel, "Нижняя граница 95%", "Верхняя граница 95%", "Выборка" });
        WriteHeader(sheet, headers);

        bool wholeYears = r.Years.All(Formatting.IsWholeNumber) && r.FutureYears.All(Formatting.IsWholeNumber);
        int row = 2;
        for (int i = 0; i < r.Years.Length; i++, row++)
        {
            SetNumber(sheet.Cell(row, 1), r.Years[i], wholeYears ? "0" : "0.##");
            SetNumber(sheet.Cell(row, 2), r.Original[i], null);
            if (r.SmoothingApplied)
            {
                SetNumber(sheet.Cell(row, 3), r.Smoothed[i], "0.0000");
            }

            SetNumber(sheet.Cell(row, predictionColumn), r.Predictions[i], "0.0000");
            string sample = r.TestEqualsTrain ? "Обучающая = тестовая" : i < r.TrainCount ? "Обучающая" : "Тестовая";
            sheet.Cell(row, sampleColumn).Value = sample;
        }

        for (int i = 0; i < r.FutureYears.Length; i++, row++)
        {
            SetNumber(sheet.Cell(row, 1), r.FutureYears[i], wholeYears ? "0" : "0.##");
            SetNumber(sheet.Cell(row, predictionColumn), r.Forecast.Mean[i], "0.0000");
            SetNumber(sheet.Cell(row, lowerColumn), r.Forecast.Lower[i], "0.0000");
            SetNumber(sheet.Cell(row, upperColumn), r.Forecast.Upper[i], "0.0000");
            sheet.Cell(row, sampleColumn).Value = "Прогноз";
            sheet.Range(row, 1, row, sampleColumn).Style.Fill.BackgroundColor = ForecastFill;
        }

        int noteRow = row + 1;
        sheet.Cell(noteRow, 1).Value = $"Модель: {r.Model.Name} {r.Model.Summary}. {r.Model.ShortFormula}";
        sheet.Cell(noteRow + 1, 1).Value = r.SmoothingApplied
            ? "Прогнозы на годы датасета — одношаговые: параметры оценены на обучающей выборке, в качестве истории используются фактические сглаженные значения."
            : "Сглаживание не применялось. Прогнозы на годы датасета — одношаговые: параметры оценены на обучающей выборке, в качестве истории используются фактические исходные значения.";
        int missing = r.Model.FirstAvailablePrediction;
        if (missing > 0)
        {
            sheet.Cell(noteRow + 2, 1).Value = $"Для первых {missing} лет прогноз не строится: модели нужны {missing} предыдущих значений ряда (разности порядка d = {r.Model.D} и лаговые входы).";
        }

        sheet.Column(1).Width = 10;
        for (int c = 2; c < sampleColumn; c++)
        {
            sheet.Column(c).Width = 21;
        }

        sheet.Column(sampleColumn).Width = 22;
        sheet.SheetView.FreezeRows(1);
    }

    private static void WriteTestsSheet(IXLWorksheet sheet, AnalysisResult r)
    {
        WriteHeader(sheet, new[] { "Показатель", "Значение", "Пояснение" });
        int row = 2;
        string? section = null;
        foreach (var entry in ReportBuilder.BuildEntries(r))
        {
            if (entry.Section != section)
            {
                sheet.Cell(row, 1).Value = entry.Section;
                var sectionRange = sheet.Range(row, 1, row, 3);
                sectionRange.Merge();
                sectionRange.Style.Font.Bold = true;
                sectionRange.Style.Fill.BackgroundColor = SectionFill;
                section = entry.Section;
                row++;
            }

            sheet.Cell(row, 1).Value = entry.Name;
            var valueCell = sheet.Cell(row, 2);
            switch (entry.Value)
            {
                case double number:
                    SetNumber(valueCell, number, Formatting.ExcelNumberFormat(number));
                    if (double.IsNaN(number))
                    {
                        valueCell.Value = "н/д";
                    }
                    else if (double.IsInfinity(number))
                    {
                        valueCell.Value = Formatting.Number(number);
                    }

                    valueCell.Style.Alignment.Horizontal = XLAlignmentHorizontalValues.Left;
                    break;
                case int integer:
                    valueCell.Value = (double)integer;
                    valueCell.Style.Alignment.Horizontal = XLAlignmentHorizontalValues.Left;
                    break;
                case string text:
                    valueCell.Value = text;
                    break;
            }

            sheet.Cell(row, 3).Value = entry.Comment;
            row++;
        }

        sheet.Column(1).Width = 48;
        sheet.Column(2).Width = 70;
        sheet.Column(3).Width = 80;
        var body = sheet.Range(1, 1, Math.Max(1, row - 1), 3);
        body.Style.Alignment.WrapText = true;
        body.Style.Alignment.Vertical = XLAlignmentVerticalValues.Top;
        sheet.SheetView.FreezeRows(1);
    }

    private static void WriteAutocorrelationSheet(IXLWorksheet sheet, AnalysisResult r)
    {
        string[] headers =
        {
            "Лаг k", $"r(k) {r.SeriesNameGenitive}", "Значимость r(k)",
            "Q Льюнга — Бокса", "df", "p-значение", "Вывод по лагам 1…k"
        };
        WriteHeader(sheet, headers);
        double bound = ReportBuilder.AcfBound(r);
        int row = 2;
        foreach (var item in r.Autocorrelation)
        {
            sheet.Cell(row, 1).Value = (double)item.Lag;
            SetNumber(sheet.Cell(row, 2), item.SeriesAcf, "0.0000");
            sheet.Cell(row, 3).Value = ReportBuilder.AcfSignificance(item.SeriesAcf, bound);
            SetNumber(sheet.Cell(row, 4), item.LjungBoxQ, "0.0000");
            sheet.Cell(row, 5).Value = (double)item.LjungBoxDf;
            SetNumber(sheet.Cell(row, 6), item.LjungBoxP, Formatting.ExcelNumberFormat(item.LjungBoxP));
            sheet.Cell(row, 7).Value = item.LjungBoxDf <= 0 || !double.IsFinite(item.LjungBoxP)
                ? "не применяется"
                : item.LjungBoxP < AnalysisPipeline.Significance ? "автокорреляция есть" : "автокорреляции нет";
            row++;
        }

        row++;
        sheet.Cell(row, 1).Value = $"Граница значимости r(k) ±1.96/√n: {Formatting.Number(bound)}";
        row++;
        sheet.Cell(row, 1).Value = "Вывод по тесту Льюнга — Бокса: " + ReportBuilder.LjungBoxConclusion(r);
        sheet.Cell(row, 1).Style.Font.Bold = true;
        row++;
        sheet.Cell(row, 1).Value = r.Model.LjungBoxAdjustment > 0
            ? $"r(k) — по {(r.SmoothingApplied ? "сглаженным" : "исходным")} данным обучающей выборки; тест Льюнга — Бокса — по остаткам модели, df = k − p − q."
            : $"r(k) — по {(r.SmoothingApplied ? "сглаженным" : "исходным")} данным обучающей выборки; тест Льюнга — Бокса — по остаткам модели, df = k.";

        sheet.Column(1).Width = 10;
        for (int c = 2; c <= 6; c++)
        {
            sheet.Column(c).Width = 20;
        }

        sheet.Column(7).Width = 26;

        sheet.SheetView.FreezeRows(1);
    }

    private static void WriteTableSheet(IXLWorksheet sheet, TableData table)
    {
        WriteHeader(sheet, table.Headers);
        int row = 2;
        for (int index = 0; index < table.Rows.Count; index++, row++)
        {
            var values = table.Rows[index];
            for (int column = 0; column < values.Length; column++)
            {
                var cell = sheet.Cell(row, column + 1);
                switch (values[column])
                {
                    case double number:
                        SetNumber(cell, number, Formatting.ExcelNumberFormat(number));
                        if (!double.IsFinite(number))
                        {
                            cell.Value = Formatting.Number(number);
                        }

                        break;
                    case int integer:
                        cell.Value = (double)integer;
                        break;
                    case string text:
                        cell.Value = text;
                        break;
                }
            }

            if (index == table.HighlightRow)
            {
                sheet.Range(row, 1, row, table.Headers.Length).Style.Font.Bold = true;
            }
        }

        if (!string.IsNullOrEmpty(table.Note))
        {
            sheet.Cell(row + 1, 1).Value = table.Note;
        }

        for (int column = 1; column <= table.Headers.Length; column++)
        {
            sheet.Column(column).Width = Math.Max(10, table.Headers[column - 1].Length + 4);
        }

        sheet.SheetView.FreezeRows(1);
    }

    private static void WriteHeader(IXLWorksheet sheet, IReadOnlyList<string> headers)
    {
        for (int c = 0; c < headers.Count; c++)
        {
            sheet.Cell(1, c + 1).Value = headers[c];
        }

        var range = sheet.Range(1, 1, 1, headers.Count);
        range.Style.Font.Bold = true;
        range.Style.Fill.BackgroundColor = HeaderFill;
        range.Style.Alignment.WrapText = true;
        range.Style.Alignment.Vertical = XLAlignmentVerticalValues.Center;
    }

    private static void SetNumber(IXLCell cell, double value, string? format)
    {
        if (!double.IsFinite(value))
        {
            return;
        }

        cell.Value = value;
        if (format is not null)
        {
            cell.Style.NumberFormat.Format = format;
        }
    }
}
