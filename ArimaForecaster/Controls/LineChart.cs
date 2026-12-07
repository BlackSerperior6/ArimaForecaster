using System.Globalization;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Media;

namespace ArimaForecaster.Controls;

public sealed record ChartSeries(string Name, double[] X, double[] Y, Color Color, double Thickness, bool Dashed, bool Markers);

public sealed record ChartBand(double[] X, double[] Lower, double[] Upper, Color Color);

public sealed record ChartMarker(double X, string Label);

public sealed class LineChart : Control
{
    private static readonly Typeface LabelTypeface = new(FontFamily.Default);
    private static readonly IBrush LabelBrush = new SolidColorBrush(Color.Parse("#4B5563"));
    private static readonly IPen GridPen = new Pen(new SolidColorBrush(Color.Parse("#E5E7EB")), 1);
    private static readonly IPen AxisPen = new Pen(new SolidColorBrush(Color.Parse("#9CA3AF")), 1);
    private static readonly IPen MarkerPen = new Pen(new SolidColorBrush(Color.Parse("#6B7280")), 1, new DashStyle(new double[] { 4, 4 }, 0));

    private IReadOnlyList<ChartSeries> _series = Array.Empty<ChartSeries>();
    private ChartBand? _band;
    private IReadOnlyList<ChartMarker> _markers = Array.Empty<ChartMarker>();

    public LineChart()
    {
        ClipToBounds = true;
        MinHeight = 200;
    }

    public void SetData(IReadOnlyList<ChartSeries> series, ChartBand? band, IReadOnlyList<ChartMarker> markers)
    {
        _series = series;
        _band = band;
        _markers = markers;
        InvalidateVisual();
    }

    public void Clear() => SetData(Array.Empty<ChartSeries>(), null, Array.Empty<ChartMarker>());

    protected override void OnPropertyChanged(AvaloniaPropertyChangedEventArgs change)
    {
        base.OnPropertyChanged(change);
        if (change.Property == BoundsProperty)
        {
            InvalidateVisual();
        }
    }

    public override void Render(DrawingContext context)
    {
        base.Render(context);
        var size = Bounds.Size;
        context.FillRectangle(Brushes.White, new Rect(size));

        if (!TryGetRange(out double xMin, out double xMax, out double yMin, out double yMax))
        {
            DrawLabel(context, "Загрузите файл и нажмите «Рассчитать»", new Point(size.Width / 2, size.Height / 2), Brushes.Gray, 14, 0.5, 0.5);
            return;
        }

        if (xMax - xMin < 1e-12)
        {
            xMin -= 1;
            xMax += 1;
        }

        if (yMax - yMin < 1e-12)
        {
            double pad = Math.Abs(yMax) * 0.1 + 1;
            yMin -= pad;
            yMax += pad;
        }
        else
        {
            double pad = (yMax - yMin) * 0.06;
            yMin -= pad;
            yMax += pad;
        }

        const double left = 76;
        const double right = 24;
        const double top = 40;
        const double bottom = 34;
        var plot = new Rect(left, top, Math.Max(10, size.Width - left - right), Math.Max(10, size.Height - top - bottom));

        Point Map(double x, double y) => new(
            plot.X + (x - xMin) / (xMax - xMin) * plot.Width,
            plot.Bottom - (y - yMin) / (yMax - yMin) * plot.Height);

        foreach (double tick in Ticks(yMin, yMax, Math.Max(2, (int)(plot.Height / 50)), 0))
        {
            double y = Map(xMin, tick).Y;
            context.DrawLine(GridPen, new Point(plot.Left, y), new Point(plot.Right, y));
            DrawLabel(context, FormatTick(tick), new Point(plot.Left - 6, y), LabelBrush, 11, 1, 0.5);
        }

        foreach (double tick in Ticks(xMin, xMax, Math.Max(2, (int)(plot.Width / 70)), 1))
        {
            double x = Map(tick, yMin).X;
            context.DrawLine(GridPen, new Point(x, plot.Top), new Point(x, plot.Bottom));
            DrawLabel(context, tick.ToString("0.##", CultureInfo.InvariantCulture), new Point(x, plot.Bottom + 4), LabelBrush, 11, 0.5, 0);
        }

        using (context.PushClip(plot))
        {
            if (_band is { } band && band.X.Length > 0)
            {
                var geometry = new StreamGeometry();
                using (var g = geometry.Open())
                {
                    g.BeginFigure(Map(band.X[0], band.Upper[0]), true);
                    for (int i = 1; i < band.X.Length; i++)
                    {
                        g.LineTo(Map(band.X[i], band.Upper[i]));
                    }

                    for (int i = band.X.Length - 1; i >= 0; i--)
                    {
                        g.LineTo(Map(band.X[i], band.Lower[i]));
                    }

                    g.EndFigure(true);
                }

                context.DrawGeometry(new SolidColorBrush(band.Color, 0.18), null, geometry);
            }

            foreach (var marker in _markers)
            {
                double x = Map(marker.X, yMin).X;
                context.DrawLine(MarkerPen, new Point(x, plot.Top), new Point(x, plot.Bottom));
                DrawLabel(context, marker.Label, new Point(x + 4, plot.Top + 4), LabelBrush, 11, 0, 0);
            }

            foreach (var series in _series)
            {
                var brush = new SolidColorBrush(series.Color);
                var pen = new Pen(brush, series.Thickness, series.Dashed ? new DashStyle(new double[] { 5, 3 }, 0) : null);
                var geometry = new StreamGeometry();
                using (var g = geometry.Open())
                {
                    bool open = false;
                    for (int i = 0; i < series.X.Length; i++)
                    {
                        if (!double.IsFinite(series.X[i]) || !double.IsFinite(series.Y[i]))
                        {
                            if (open)
                            {
                                g.EndFigure(false);
                                open = false;
                            }

                            continue;
                        }

                        var point = Map(series.X[i], series.Y[i]);
                        if (!open)
                        {
                            g.BeginFigure(point, false);
                            open = true;
                        }
                        else
                        {
                            g.LineTo(point);
                        }
                    }

                    if (open)
                    {
                        g.EndFigure(false);
                    }
                }

                context.DrawGeometry(null, pen, geometry);
                if (series.Markers)
                {
                    for (int i = 0; i < series.X.Length; i++)
                    {
                        if (double.IsFinite(series.X[i]) && double.IsFinite(series.Y[i]))
                        {
                            context.DrawEllipse(brush, null, Map(series.X[i], series.Y[i]), 2.6, 2.6);
                        }
                    }
                }
            }
        }

        context.DrawRectangle(null, AxisPen, plot);

        double legendX = plot.Left;
        foreach (var series in _series)
        {
            var brush = new SolidColorBrush(series.Color);
            var pen = new Pen(brush, Math.Max(2, series.Thickness), series.Dashed ? new DashStyle(new double[] { 5, 3 }, 0) : null);
            double legendY = 18;
            context.DrawLine(pen, new Point(legendX, legendY), new Point(legendX + 20, legendY));
            var text = CreateText(series.Name, LabelBrush, 12);
            context.DrawText(text, new Point(legendX + 26, legendY - text.Height / 2));
            legendX += 26 + text.Width + 18;
        }
    }

    private bool TryGetRange(out double xMin, out double xMax, out double yMin, out double yMax)
    {
        xMin = double.PositiveInfinity;
        xMax = double.NegativeInfinity;
        yMin = double.PositiveInfinity;
        yMax = double.NegativeInfinity;
        foreach (var series in _series)
        {
            for (int i = 0; i < series.X.Length; i++)
            {
                Include(series.X[i], series.Y[i], ref xMin, ref xMax, ref yMin, ref yMax);
            }
        }

        if (_band is { } band)
        {
            for (int i = 0; i < band.X.Length; i++)
            {
                Include(band.X[i], band.Lower[i], ref xMin, ref xMax, ref yMin, ref yMax);
                Include(band.X[i], band.Upper[i], ref xMin, ref xMax, ref yMin, ref yMax);
            }
        }

        return double.IsFinite(xMin) && double.IsFinite(yMin);
    }

    private static void Include(double x, double y, ref double xMin, ref double xMax, ref double yMin, ref double yMax)
    {
        if (!double.IsFinite(x) || !double.IsFinite(y))
        {
            return;
        }

        xMin = Math.Min(xMin, x);
        xMax = Math.Max(xMax, x);
        yMin = Math.Min(yMin, y);
        yMax = Math.Max(yMax, y);
    }

    private static IEnumerable<double> Ticks(double min, double max, int count, double minimumStep)
    {
        double step = Math.Max(minimumStep, NiceStep((max - min) / Math.Max(1, count)));
        double start = Math.Ceiling(min / step) * step;
        for (int i = 0; i < 1000; i++)
        {
            double value = start + i * step;
            if (value > max + step * 1e-9)
            {
                yield break;
            }

            yield return Math.Abs(value) < step * 1e-9 ? 0 : value;
        }
    }

    private static double NiceStep(double raw)
    {
        if (!(raw > 0) || !double.IsFinite(raw))
        {
            return 1;
        }

        double magnitude = Math.Pow(10, Math.Floor(Math.Log10(raw)));
        double fraction = raw / magnitude;
        double nice = fraction <= 1 ? 1 : fraction <= 2 ? 2 : fraction <= 5 ? 5 : 10;
        return nice * magnitude;
    }

    private static string FormatTick(double value)
    {
        double a = Math.Abs(value);
        if (a != 0 && (a >= 1e6 || a < 1e-3))
        {
            return value.ToString("0.##E+0", CultureInfo.InvariantCulture);
        }

        return value.ToString("0.###", CultureInfo.InvariantCulture);
    }

    private static FormattedText CreateText(string text, IBrush brush, double size) =>
        new(text, CultureInfo.CurrentCulture, FlowDirection.LeftToRight, LabelTypeface, size, brush);

    private static void DrawLabel(DrawingContext context, string text, Point anchor, IBrush brush, double size, double horizontalAlign, double verticalAlign)
    {
        var formatted = CreateText(text, brush, size);
        context.DrawText(formatted, new Point(anchor.X - formatted.Width * horizontalAlign, anchor.Y - formatted.Height * verticalAlign));
    }
}
