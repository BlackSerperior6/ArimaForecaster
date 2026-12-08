using System.Text;

namespace ArimaForecaster.Analysis;

public sealed class ArimaModel : IForecastModel
{
    private const double NormalQuantile975 = 1.959963984540054;

    private readonly double[] _undifferenceWeights;

    private ArimaModel(int p, int d, int q, bool hasConstant, double mu, double[] phi, double[] theta, double sse, int observations, int startIndex)
    {
        P = p;
        D = d;
        Q = q;
        HasConstant = hasConstant;
        Mu = mu;
        Phi = phi;
        Theta = theta;
        Sse = sse;
        Observations = observations;
        StartIndex = startIndex;
        _undifferenceWeights = Differencing.UndifferenceWeights(d);
        Sigma2 = Math.Max(sse / observations, 1e-300);
        LogLikelihood = -0.5 * observations * (Math.Log(2 * Math.PI * Sigma2) + 1);
        int k = ParameterCount + 1;
        Aic = -2 * LogLikelihood + 2 * k;
        Aicc = observations - k - 1 > 0 ? Aic + 2.0 * k * (k + 1) / (observations - k - 1) : double.PositiveInfinity;
    }

    public int P { get; }
    public int D { get; }
    public int Q { get; }
    public bool HasConstant { get; }
    public double Mu { get; }
    public double[] Phi { get; }
    public double[] Theta { get; }
    public double Sse { get; }
    public int Observations { get; }
    public int StartIndex { get; }
    public double Sigma2 { get; }
    public double LogLikelihood { get; }
    public double Aic { get; }
    public double Aicc { get; }

    public int ParameterCount => P + Q + (HasConstant ? 1 : 0);

    public double Constant => HasConstant ? Mu * (1 - Phi.Sum()) : 0;

    public ModelKind Kind => ModelKind.Arima;

    public string Name => $"ARIMA({P},{D},{Q})";

    public string Summary => !HasConstant ? "без константы" : D == 0 ? "с константой" : "с дрейфом";

    public string ConstantDescription => Summary;

    public string PredictionLabel => "Прогноз ARIMA";

    public string ShortFormula => OperatorForm();

    public int FirstAvailablePrediction => D;

    public int FirstEvaluatedIndex => D + P;

    public int EffectiveParameters => P + Q;

    public int LjungBoxAdjustment => P + Q;

    public string IntervalMethod => "аналитически, через ψ-веса модели и нормальное распределение ошибок";

    public TableData? ParametersTable => null;

    public static double[] Difference(double[] y, int d) => Differencing.Apply(y, d);

    public static ArimaModel? Fit(double[] y, int p, int d, int q, int startIndex)
    {
        var w = Differencing.Apply(y, d);
        int m = w.Length;
        int start = Math.Max(startIndex, p);
        int observations = m - start;
        bool hasConstant = d < 2;
        int k = p + q + (hasConstant ? 1 : 0) + 1;
        if (observations < k + 2)
        {
            return null;
        }

        double meanW = w.Average();
        double sdW = Math.Sqrt(w.Sum(v => (v - meanW) * (v - meanW)) / m);
        if (sdW < 1e-12)
        {
            sdW = Math.Max(Math.Abs(meanW) * 1e-3, 1e-8);
        }

        int dimension = (hasConstant ? 1 : 0) + p + q;
        double Objective(double[] parameters)
        {
            var (mu, phi, theta) = Decode(parameters, hasConstant, meanW, sdW, p, q);
            return ConditionalSse(w, mu, phi, theta, start);
        }

        var best = new double[dimension];
        if (dimension > 0)
        {
            best = NelderMead.Minimize(Objective, best, Enumerable.Repeat(0.5, dimension).ToArray());
            best = NelderMead.Minimize(Objective, best, Enumerable.Repeat(0.1, dimension).ToArray());
            best = NelderMead.Minimize(Objective, best, Enumerable.Repeat(0.02, dimension).ToArray());
        }

        var (muFinal, phiFinal, thetaFinal) = Decode(best, hasConstant, meanW, sdW, p, q);
        double sse = ConditionalSse(w, muFinal, phiFinal, thetaFinal, start);
        if (!double.IsFinite(sse))
        {
            return null;
        }

        return new ArimaModel(p, d, q, hasConstant, muFinal, phiFinal, thetaFinal, sse, observations, start);
    }

    private static (double Mu, double[] Phi, double[] Theta) Decode(double[] parameters, bool hasConstant, double meanW, double sdW, int p, int q)
    {
        int index = 0;
        double mu = hasConstant ? meanW + sdW * parameters[index++] : 0;
        var phi = PartialToCoefficients(parameters, index, p);
        index += p;
        var theta = PartialToCoefficients(parameters, index, q);
        for (int j = 0; j < theta.Length; j++)
        {
            theta[j] = -theta[j];
        }

        return (mu, phi, theta);
    }

    private static double[] PartialToCoefficients(double[] parameters, int offset, int count)
    {
        var coefficients = new double[count];
        var buffer = new double[count];
        for (int k = 0; k < count; k++)
        {
            double r = Math.Tanh(parameters[offset + k]);
            for (int j = 0; j < k; j++)
            {
                buffer[j] = coefficients[j] - r * coefficients[k - 1 - j];
            }

            for (int j = 0; j < k; j++)
            {
                coefficients[j] = buffer[j];
            }

            coefficients[k] = r;
        }

        return coefficients;
    }

    private static double[] Residuals(double[] w, double mu, double[] phi, double[] theta)
    {
        int p = phi.Length;
        int q = theta.Length;
        int m = w.Length;
        var e = new double[m];
        for (int t = p; t < m; t++)
        {
            double prediction = mu;
            for (int i = 1; i <= p; i++)
            {
                prediction += phi[i - 1] * (w[t - i] - mu);
            }

            for (int j = 1; j <= q && t - j >= 0; j++)
            {
                prediction += theta[j - 1] * e[t - j];
            }

            e[t] = w[t] - prediction;
        }

        return e;
    }

    private static double ConditionalSse(double[] w, double mu, double[] phi, double[] theta, int start)
    {
        var e = Residuals(w, mu, phi, theta);
        double sum = 0;
        for (int t = start; t < e.Length; t++)
        {
            sum += e[t] * e[t];
        }

        return double.IsFinite(sum) ? sum : double.MaxValue;
    }

    public double[] ComputeResiduals(double[] y) => Residuals(Differencing.Apply(y, D), Mu, Phi, Theta);

    public double[] PredictInSample(double[] y)
    {
        var w = Differencing.Apply(y, D);
        var e = Residuals(w, Mu, Phi, Theta);
        var predictions = new double[y.Length];
        Array.Fill(predictions, double.NaN);
        for (int t = D; t < y.Length; t++)
        {
            int wi = t - D;
            double wHat = Mu;
            for (int i = 1; i <= P; i++)
            {
                if (wi - i >= 0)
                {
                    wHat += Phi[i - 1] * (w[wi - i] - Mu);
                }
            }

            for (int j = 1; j <= Q; j++)
            {
                if (wi - j >= 0)
                {
                    wHat += Theta[j - 1] * e[wi - j];
                }
            }

            double yHat = wHat;
            for (int k = 1; k <= D; k++)
            {
                yHat += _undifferenceWeights[k - 1] * y[t - k];
            }

            predictions[t] = yHat;
        }

        return predictions;
    }

    public FeatureSet BuildFeatures(double[] y)
    {
        int levelLags = P + D;
        var names = Enumerable.Range(1, levelLags).Select(i => $"Y(t−{i})")
            .Concat(Enumerable.Range(1, Q).Select(j => $"ε(t−{j})"))
            .ToArray();
        var residuals = ComputeResiduals(y);
        int start = Math.Max(levelLags, D + Q);
        var rows = new List<double[]>();
        for (int t = start; t < y.Length; t++)
        {
            var row = new double[names.Length];
            for (int i = 1; i <= levelLags; i++)
            {
                row[i - 1] = y[t - i];
            }

            int wi = t - D;
            for (int j = 1; j <= Q; j++)
            {
                row[levelLags + j - 1] = residuals[wi - j];
            }

            rows.Add(row);
        }

        return new FeatureSet(names, rows.ToArray());
    }

    public double PredictFromFeatures(double[] features)
    {
        int levelLags = P + D;
        double prediction = Mu;
        for (int i = 1; i <= P; i++)
        {
            prediction += Phi[i - 1] * (Differencing.DifferenceFromLevelLags(features, i, D) - Mu);
        }

        for (int j = 1; j <= Q; j++)
        {
            prediction += Theta[j - 1] * features[levelLags + j - 1];
        }

        for (int k = 1; k <= D; k++)
        {
            prediction += _undifferenceWeights[k - 1] * features[k - 1];
        }

        return prediction;
    }

    public double[] ExpandedAr()
    {
        var polynomial = new double[P + 1];
        polynomial[0] = 1;
        for (int i = 1; i <= P; i++)
        {
            polynomial[i] = -Phi[i - 1];
        }

        for (int k = 0; k < D; k++)
        {
            var next = new double[polynomial.Length + 1];
            for (int i = 0; i < polynomial.Length; i++)
            {
                next[i] += polynomial[i];
                next[i + 1] -= polynomial[i];
            }

            polynomial = next;
        }

        var result = new double[polynomial.Length - 1];
        for (int i = 1; i < polynomial.Length; i++)
        {
            result[i - 1] = -polynomial[i];
        }

        return result;
    }

    public ForecastResult Forecast(double[] y, int horizon)
    {
        var w = Differencing.Apply(y, D);
        var e = Residuals(w, Mu, Phi, Theta);
        var wExtended = new List<double>(w);
        var eExtended = new List<double>(e);
        for (int s = 0; s < horizon; s++)
        {
            int t = wExtended.Count;
            double prediction = Mu;
            for (int i = 1; i <= P; i++)
            {
                if (t - i >= 0)
                {
                    prediction += Phi[i - 1] * (wExtended[t - i] - Mu);
                }
            }

            for (int j = 1; j <= Q; j++)
            {
                if (t - j >= 0)
                {
                    prediction += Theta[j - 1] * eExtended[t - j];
                }
            }

            wExtended.Add(prediction);
            eExtended.Add(0);
        }

        var yExtended = new List<double>(y);
        var mean = new double[horizon];
        for (int s = 0; s < horizon; s++)
        {
            int t = yExtended.Count;
            double value = wExtended[w.Length + s];
            for (int k = 1; k <= D; k++)
            {
                value += _undifferenceWeights[k - 1] * yExtended[t - k];
            }

            yExtended.Add(value);
            mean[s] = value;
        }

        var arStar = ExpandedAr();
        var psi = new double[Math.Max(horizon, 1)];
        psi[0] = 1;
        for (int j = 1; j < horizon; j++)
        {
            double value = j <= Q ? Theta[j - 1] : 0;
            for (int i = 1; i <= Math.Min(j, arStar.Length); i++)
            {
                value += arStar[i - 1] * psi[j - i];
            }

            psi[j] = value;
        }

        var lower = new double[horizon];
        var upper = new double[horizon];
        var standardErrors = new double[horizon];
        double cumulative = 0;
        for (int s = 0; s < horizon; s++)
        {
            cumulative += psi[s] * psi[s];
            standardErrors[s] = Math.Sqrt(Sigma2 * cumulative);
            lower[s] = mean[s] - NormalQuantile975 * standardErrors[s];
            upper[s] = mean[s] + NormalQuantile975 * standardErrors[s];
        }

        return new ForecastResult(mean, lower, upper, standardErrors);
    }

    public IReadOnlyList<ReportEntry> Describe(string section)
    {
        var list = new List<ReportEntry>
        {
            new(section, "Модель", $"{Name} {Summary}"),
            new(section, "Математический вид (операторная форма)", OperatorForm(),
                "B — оператор сдвига назад: B·Y(t) = Y(t−1); ε(t) — белый шум"),
            new(section, "Математический вид (развёрнутая форма)", ExpandedForm())
        };

        if (!HasConstant)
        {
            list.Add(new(section, "Почему в модели нет константы", "при d ≥ 2 константа не включается",
                $"константа при d = {D} означала бы, что {D}-я разность ряда в среднем постоянна и не равна нулю, и прогноз шёл бы по многочлену степени {D}: при d = 2 — по параболе (постоянное ускорение роста), при большем d — ещё круче. Такие прогнозы быстро становятся неправдоподобными, поэтому при d ≥ 2 константу не используют (так же по умолчанию поступает auto.arima в R). Модель без константы продлевает последний наклон ряда"));
        }

        if (HasConstant)
        {
            list.Add(new(section, D == 0 ? "μ (среднее ряда)" : $"μ (среднее ряда ∇{Formatting.Superscript(D)}Y)", Mu));
            list.Add(new(section, "c = μ·(1 − Σφ)", Constant));
        }

        for (int i = 1; i <= P; i++)
        {
            list.Add(new(section, $"φ{Formatting.Subscript(i)}", Phi[i - 1], "коэффициент авторегрессии"));
        }

        for (int j = 1; j <= Q; j++)
        {
            list.Add(new(section, $"θ{Formatting.Subscript(j)}", Theta[j - 1], "коэффициент скользящего среднего"));
        }

        list.Add(new(section, "Логарифм правдоподобия", LogLikelihood));
        list.Add(new(section, "AIC", Aic));
        list.Add(new(section, "AICc", Aicc));
        list.Add(new(section, "Наблюдений в оценке", Observations));
        list.Add(new(section, "Метод оценки",
            "условный МНК (CSS), оптимизация Нелдера — Мида; стационарность и обратимость обеспечены параметризацией через частные автокорреляции"));
        list.Add(new(section, "Интервалы прогноза", IntervalMethod));
        return list;
    }

    public string OperatorForm()
    {
        var sb = new StringBuilder();
        if (P > 0)
        {
            sb.Append("(1");
            for (int i = 1; i <= P; i++)
            {
                sb.Append(SignedTerm(-Phi[i - 1], BackShift(i)));
            }

            sb.Append(')');
        }

        if (D > 0)
        {
            sb.Append(D == 1 ? "(1 − B)" : $"(1 − B){Formatting.Superscript(D)}");
        }

        sb.Append(P > 0 || D > 0 ? "·Y(t) = " : "Y(t) = ");
        if (HasConstant)
        {
            sb.Append(Formatting.Coefficient(Constant)).Append(" + ");
        }

        if (Q > 0)
        {
            sb.Append("(1");
            for (int j = 1; j <= Q; j++)
            {
                sb.Append(SignedTerm(Theta[j - 1], BackShift(j)));
            }

            sb.Append(")·ε(t)");
        }
        else
        {
            sb.Append("ε(t)");
        }

        return sb.ToString();
    }

    public string ExpandedForm()
    {
        var sb = new StringBuilder("Y(t) = ");
        bool first = true;
        if (HasConstant)
        {
            sb.Append(Formatting.Coefficient(Constant));
            first = false;
        }

        var ar = ExpandedAr();
        for (int i = 1; i <= ar.Length; i++)
        {
            double c = ar[i - 1];
            if (Math.Abs(c) < 1e-12)
            {
                continue;
            }

            if (first)
            {
                sb.Append(c < 0 ? "−" : string.Empty);
            }
            else
            {
                sb.Append(c < 0 ? " − " : " + ");
            }

            sb.Append(Formatting.Coefficient(Math.Abs(c))).Append('·').Append($"Y(t−{i})");
            first = false;
        }

        sb.Append(first ? "ε(t)" : " + ε(t)");
        for (int j = 1; j <= Q; j++)
        {
            sb.Append(SignedTerm(Theta[j - 1], $"ε(t−{j})"));
        }

        return sb.ToString();
    }

    private static string SignedTerm(double coefficient, string label) =>
        (coefficient < 0 ? " − " : " + ") + Formatting.Coefficient(Math.Abs(coefficient)) + "·" + label;

    private static string BackShift(int power) => power == 1 ? "B" : "B" + Formatting.Superscript(power);
}
