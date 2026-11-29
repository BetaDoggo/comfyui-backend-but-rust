using System.Globalization;

namespace KreaRust.LongVideo;

/// <summary>Undoes the darkening of a section that continues another. Runs give back what they were shown a little darker (with
/// pi-H3's adapters about 5 to 10 levels of 255), and as each section is made from the one before it, that adds up. The section's
/// first frame is compared with the frame it continues, and a curve per channel brings the whole clip to it.</summary>
public static class BrightnessMatch
{
    /// <summary>The size frames are compared at.</summary>
    public const int Width = 192, Height = 128;

    /// <summary>How alike two frames must be (the correlation of their brightness) to be the same picture: a pinned first frame
    /// came out at 0.998, different framings of one scene at 0.33.</summary>
    const double SamePicture = 0.95;

    /// <summary>Brings a value x (0 to 1) to (Lift + (1 - Lift) x)^Gamma. White stays white.</summary>
    public readonly record struct Curve(double Lift, double Gamma)
    {
        public double Apply(double x) => Math.Pow(Math.Max(0, Lift + (1 - Lift) * x), Gamma);
    }

    /// <summary>What was measured on pi-H3's 4-step DWD adapter, for a section whose first frame isn't the one before it.</summary>
    public static readonly Curve[] PiH3 = [new(0.015, 0.96), new(0.015, 0.93), new(0.015, 0.93)];

    /// <summary>Whether two RGB frames of the compared size are the same picture.</summary>
    public static bool Same(byte[] a, byte[] b)
    {
        int n = Width * Height;
        double[] x = new double[n], y = new double[n];
        for (int i = 0; i < n; i++)
        {
            x[i] = a[i * 3] + a[i * 3 + 1] + a[i * 3 + 2];
            y[i] = b[i * 3] + b[i * 3 + 1] + b[i * 3 + 2];
        }
        double mx = x.Average(), my = y.Average(), xy = 0, xx = 0, yy = 0;
        for (int i = 0; i < n; i++)
        {
            xy += (x[i] - mx) * (y[i] - my);
            xx += (x[i] - mx) * (x[i] - mx);
            yy += (y[i] - my) * (y[i] - my);
        }
        return xx > 0 && yy > 0 && xy / Math.Sqrt(xx * yy) >= SamePicture;
    }

    /// <summary>The curves that bring RGB frame <paramref name="made"/> to <paramref name="wanted"/>, the same picture. They can't
    /// change it by more than the search covers: this is for small shifts.</summary>
    public static Curve[] Fit(byte[] made, byte[] wanted)
    {
        Curve[] result = new Curve[3];
        for (int c = 0; c < 3; c++)
        {
            // what each value should be, on average
            double[] sum = new double[256];
            int[] count = new int[256];
            for (int i = c; i < Width * Height * 3; i += 3)
            {
                sum[made[i]] += wanted[i];
                count[made[i]]++;
            }
            double best = double.MaxValue;
            for (int l = -12; l <= 12; l++)
            {
                for (int g = 70; g <= 130; g++)
                {
                    Curve curve = new(l * 0.005, g * 0.01);
                    double error = 0;
                    for (int v = 0; v < 256; v++)
                    {
                        if (count[v] > 0)
                        {
                            error += count[v] * Math.Abs(255 * curve.Apply(v / 255.0) - sum[v] / count[v]);
                        }
                    }
                    // the plainest curve of those that do as well
                    error = error / (Width * Height) + 2 * Math.Abs(curve.Lift) + 0.2 * Math.Abs(curve.Gamma - 1);
                    if (error < best)
                    {
                        best = error;
                        result[c] = curve;
                    }
                }
            }
        }
        return result;
    }

    /// <summary>How many levels of 255 the curves raise a frame by, on average.</summary>
    public static double Change(Curve[] curves, byte[] frame)
    {
        double total = 0;
        for (int i = 0; i < frame.Length; i++)
        {
            total += 255 * curves[i % 3].Apply(frame[i] / 255.0) - frame[i];
        }
        return total / Math.Max(1, frame.Length);
    }

    static string N(double v) => v.ToString("0.#####", CultureInfo.InvariantCulture);

    /// <summary>The curves as an ffmpeg filter, in 10 bits so that they don't band.</summary>
    public static string Filter(Curve[] curves)
    {
        string lut(int c) => $"'maxval*pow(max(0,{N(curves[c].Lift)}+{N(1 - curves[c].Lift)}*val/maxval),{N(curves[c].Gamma)})'";
        return $"format=gbrp10le,lutrgb=r={lut(0)}:g={lut(1)}:b={lut(2)},format=yuv420p";
    }

    /// <summary>ffmpeg's arguments for one frame of a file at the compared size, as raw RGB, cut as a section of w x h is.</summary>
    public static string[] FrameArguments(string file, int frame, int w, int h, string output) =>
        ["-v", "error", "-i", file, "-vf", $"trim=start_frame={frame},scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h},scale={Width}:{Height}:flags=area",
            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", output];

    /// <summary>ffmpeg's arguments for a clip with the curves applied. Its sound is kept as it is.</summary>
    public static string[] Arguments(string file, Curve[] curves, string output) =>
        ["-v", "error", "-i", file, "-map", "0:v:0", "-map", "0:a:0?", "-vf", Filter(curves), "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", output];
}
