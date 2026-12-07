using System.Globalization;

namespace ArimaForecaster.Analysis;

public static class Formatting
{
    public static readonly CultureInfo Invariant = CultureInfo.InvariantCulture;

    private const string SuperscriptDigits = "⁰¹²³⁴⁵⁶⁷⁸⁹";
    private const string SubscriptDigits = "₀₁₂₃₄₅₆₇₈₉";

    public static bool UsesScientific(double value)
    {
        double a = Math.Abs(value);
        return a != 0 && (a < 1e-4 || a >= 1e7);
    }

    public static string Number(double value)
    {
        if (double.IsNaN(value))
        {
            return "н/д";
        }

        if (double.IsPositiveInfinity(value))
        {
            return "+∞";
        }

        if (double.IsNegativeInfinity(value))
        {
            return "−∞";
        }

        return value.ToString(UsesScientific(value) ? "0.000E+00" : "0.0000", Invariant);
    }

    public static string Coefficient(double value) =>
        value.ToString(UsesScientific(value) ? "0.####E+00" : "0.0###", Invariant);

    public static string ExcelNumberFormat(double value) => UsesScientific(value) ? "0.000E+00" : "0.0000";

    public static string Year(double year) =>
        Math.Abs(year - Math.Round(year)) < 1e-9
            ? Math.Round(year).ToString("0", Invariant)
            : year.ToString("0.##", Invariant);

    public static bool IsWholeNumber(double value) => Math.Abs(value - Math.Round(value)) < 1e-9;

    public static string Superscript(int value) =>
        string.Concat(value.ToString(Invariant).Select(ch => char.IsDigit(ch) ? SuperscriptDigits[ch - '0'] : ch));

    public static string Subscript(int value) =>
        string.Concat(value.ToString(Invariant).Select(ch => char.IsDigit(ch) ? SubscriptDigits[ch - '0'] : ch));
}
