using System.Globalization;
using System.Text.RegularExpressions;

namespace KreaRust.LongVideo;

/// <summary>MiniMax H3's clip lengths: 17k + 5 frames.</summary>
public static class H3Frames
{
    /// <summary>The shortest clip, and the shortest reference video.</summary>
    public const int Min = 5;

    public static int AlignUp(int frames) => frames <= Min ? Min : (frames - Min + 16) / 17 * 17 + Min;

    public static int AlignDown(int frames) => frames < Min ? 0 : (frames - Min) / 17 * 17 + Min;

    /// <summary>The frames a reference can have: a clip length no longer than what was asked for, than the previous clip, or
    /// than the new one. The engine would otherwise cut the reference's end off, which is the part that matters.</summary>
    public static int Overlap(int asked, int previous, int length) => AlignDown(Math.Min(asked, Math.Min(previous, length)));
}

/// <summary>What <c>ffmpeg -i file -map 0:v:0 -c copy -f null -</c> says about a clip.</summary>
public record class ClipInfo(string Format, int Width, int Height, double Fps, int Frames, bool HasAudio)
{
    static readonly Regex VideoLine = new(@"Stream #\d+:\d+.*?: Video: (?<format>.*?), (?<w>\d{2,5})x(?<h>\d{2,5})(?<rest>[^\n]*)");

    static readonly Regex FpsPart = new(@"([\d.]+) fps");

    static readonly Regex FrameCount = new(@"frame=\s*(\d+)");

    static readonly Regex AudioLine = new(@"Stream #\d+:\d+.*: Audio:");

    public double Seconds => Frames / Fps;

    /// <summary>Null when the report has no video stream.</summary>
    public static ClipInfo Parse(string report)
    {
        int end = report.IndexOf("Output #0");
        string input = end < 0 ? report : report[..end];
        Match video = VideoLine.Match(input);
        Match fps = FpsPart.Match(video.Groups["rest"].Value);
        MatchCollection frames = FrameCount.Matches(report);
        if (!video.Success || !fps.Success || frames.Count == 0)
        {
            return null;
        }
        return new(video.Groups["format"].Value, int.Parse(video.Groups["w"].Value), int.Parse(video.Groups["h"].Value),
            double.Parse(fps.Groups[1].Value, CultureInfo.InvariantCulture), int.Parse(frames[^1].Groups[1].Value), AudioLine.IsMatch(input));
    }
}

/// <summary>ffmpeg's arguments for cutting and joining clips named <c>0.mp4</c>, <c>1.mp4</c> and so on.</summary>
public static class ClipJoin
{
    /// <summary>Fades the sound this long at each end of a clip, in seconds, so the joins don't click.</summary>
    const double Fade = 0.02;

    static string N(double v) => v.ToString("0.######", CultureInfo.InvariantCulture);

    /// <summary>The list <c>-f concat</c> reads.</summary>
    public static string ConcatList(int clips) => string.Concat(Enumerable.Range(0, clips).Select(i => $"file '{i}.mp4'\n"));

    /// <summary>The frames from <paramref name="start"/> on, kept exactly and without sound.</summary>
    public static string[] TailArguments(string file, int start, string output) =>
        ["-v", "error", "-i", file, "-an", "-vf", $"trim=start_frame={start},setpts=PTS-STARTPTS", "-c:v", "libx264", "-qp", "0", "-preset", "ultrafast", "-pix_fmt", "yuv420p", output];

    /// <summary>The sound of <paramref name="frames"/> frames from <paramref name="start"/> on, as a WAV, with silence where
    /// the clip's sound ends first.</summary>
    public static string[] TailSoundArguments(string file, ClipInfo info, int start, int frames, string output) =>
        ["-v", "error", "-i", file, "-map", "0:a:0", "-af", $"apad,atrim=start={N(start / info.Fps)}:duration={N(frames / info.Fps)},asetpts=PTS-STARTPTS", "-c:a", "pcm_s16le", output];

    /// <summary>Joins the clips. Clips of the same format, size and frame rate keep their video as it is. Others are scaled to
    /// fit the first clip's size, with borders, and encoded again. With <paramref name="sound"/>, every clip's sound is cut or padded
    /// to its frames' length; without, the video has none.</summary>
    public static string[] Arguments(IReadOnlyList<ClipInfo> clips, bool sound, string output)
    {
        ClipInfo first = clips[0];
        bool same = clips.All(c => c.Format == first.Format && c.Width == first.Width && c.Height == first.Height && c.Fps == first.Fps);
        sound = sound && clips.Any(c => c.HasAudio);
        List<string> args = ["-v", "error"];
        if (same)
        {
            args.AddRange(["-f", "concat", "-safe", "0", "-i", "list.txt"]);
        }
        int offset = same ? 1 : 0;
        for (int i = 0; i < clips.Count; i++)
        {
            args.AddRange(["-i", $"{i}.mp4"]);
        }
        List<string> filters = [];
        string joins = "";
        for (int i = 0; i < clips.Count; i++)
        {
            ClipInfo c = clips[i];
            if (!same)
            {
                filters.Add($"[{i}:v:0]setpts=PTS-STARTPTS,fps={N(first.Fps)},scale={first.Width}:{first.Height}:force_original_aspect_ratio=decrease:flags=lanczos,pad={first.Width}:{first.Height}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p[v{i}]");
                joins += $"[v{i}]";
            }
            if (sound)
            {
                string d = N(c.Seconds);
                filters.Add(c.HasAudio
                    ? $"[{i + offset}:a:0]aformat=sample_rates=48000:channel_layouts=stereo,apad,atrim=0:{d},asetpts=PTS-STARTPTS,afade=t=in:d={N(Fade)},afade=t=out:st={N(Math.Max(0, c.Seconds - Fade))}:d={N(Fade)}[a{i}]"
                    : $"anullsrc=r=48000:cl=stereo,atrim=0:{d}[a{i}]");
                joins += $"[a{i}]";
            }
        }
        if (joins.Length > 0)
        {
            string outputs = (same ? "" : "[v]") + (sound ? "[a]" : "");
            filters.Add($"{joins}concat=n={clips.Count}:v={(same ? 0 : 1)}:a={(sound ? 1 : 0)}{outputs}");
            args.AddRange(["-filter_complex", string.Join(";", filters)]);
        }
        args.AddRange(["-map", same ? "0:v:0" : "[v]"]);
        args.AddRange(same ? ["-c:v", "copy"] : ["-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p"]);
        args.AddRange(sound ? ["-map", "[a]", "-c:a", "aac", "-b:a", "192k"] : ["-an"]);
        args.AddRange(["-movflags", "+faststart", output]);
        return [.. args];
    }
}
