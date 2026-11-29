using System.IO;

namespace KreaRust.LongVideo;

/// <summary>A folder of the extension's own, for users who have SwarmUI's saving off: the next section, the joined video and
/// a reopened project all need the files.</summary>
public class ClipStore(string root)
{
    readonly string Root = Path.GetFullPath(root);

    static readonly object SaveLock = new();

    /// <summary>Writes a file as <paramref name="name"/> (which may have folders), with a number after it that isn't taken, and
    /// returns its path in the store.</summary>
    public string Save(string name, string extension, byte[] data)
    {
        lock (SaveLock)
        {
            for (int n = 1; ; n++)
            {
                string rel = $"{name}-{n}.{extension}";
                string path = Resolve(rel) ?? throw new IOException($"'{rel}' isn't a file of the store.");
                if (File.Exists(path))
                {
                    continue;
                }
                Directory.CreateDirectory(Path.GetDirectoryName(path));
                File.WriteAllBytes(path, data);
                return rel;
            }
        }
    }

    /// <summary>The full path of a path in the store, or null for one that leads out of it.</summary>
    public string Resolve(string rel)
    {
        if (string.IsNullOrWhiteSpace(rel) || rel.IndexOfAny(Path.GetInvalidPathChars()) >= 0 || rel.Contains(':'))
        {
            return null;
        }
        string path = Path.GetFullPath(Path.Combine(Root, rel));
        return path.StartsWith(Root + Path.DirectorySeparatorChar) ? path : null;
    }

    /// <summary>The full path of a file in the store, or null where there is none.</summary>
    public string Find(string rel) => Resolve(rel) is string path && File.Exists(path) ? path : null;

    /// <summary>The only kinds of file <see cref="Clear"/> deletes.</summary>
    static readonly HashSet<string> MediaExtensions = new(StringComparer.OrdinalIgnoreCase) { ".mp4", ".webm", ".mov", ".png", ".jpg", ".jpeg", ".webp", ".gif" };

    /// <summary>The store's pictures and videos. Links aren't followed or listed, whether to files or to folders, and neither
    /// are hidden or system files.</summary>
    public List<FileInfo> Media()
    {
        DirectoryInfo root = new(Root);
        if (!root.Exists || root.Attributes.HasFlag(FileAttributes.ReparsePoint))
        {
            return [];
        }
        EnumerationOptions options = new() { RecurseSubdirectories = true, IgnoreInaccessible = true, AttributesToSkip = FileAttributes.ReparsePoint | FileAttributes.Hidden | FileAttributes.System };
        return [.. root.EnumerateFiles("*", options).Where(f => MediaExtensions.Contains(f.Extension) && Resolve(Path.GetRelativePath(Root, f.FullName)) == f.FullName)];
    }

    /// <summary>Deletes the store's pictures and videos, and nothing else: other files stay, and so do the folders. Returns how
    /// many were deleted, and how many couldn't be.</summary>
    public (int Deleted, int Failed) Clear()
    {
        int deleted = 0, failed = 0;
        lock (SaveLock)
        {
            foreach (FileInfo file in Media())
            {
                try
                {
                    file.Delete();
                    deleted++;
                }
                catch (Exception ex) when (ex is IOException || ex is UnauthorizedAccessException)
                {
                    failed++;
                }
            }
        }
        return (deleted, failed);
    }
}
