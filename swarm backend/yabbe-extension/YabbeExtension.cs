using Newtonsoft.Json.Linq;
using SwarmUI.Accounts;
using SwarmUI.Core;
using SwarmUI.Text2Image;
using SwarmUI.WebAPI;

namespace KreaRust.Yabbe;

/// <summary>Draws bounding boxes over the Generate tab's image. The page writes them into the prompt as SwarmUI's own
/// <c>&lt;bbox[x1,y1,x2,y2]:description&gt;</c> tags, which SwarmUI turns into each model's own format.</summary>
public class YabbeExtension : Extension
{
    public override void OnPreInit()
    {
        ExtensionName = "Yet Another Bounding Box Extension";
        Description = "YABBE: draw bounding boxes for MOSS Image, Ideogram and other models that read them straight over the Generate tab's image.";
        License = "GPL-3.0";
        ScriptFiles.Add("Assets/yabbe.js");
        StyleSheetFiles.Add("Assets/yabbe.css");
    }

    public override void OnInit()
    {
        API.RegisterAPICall(YabbeFormats, false, Permissions.FundamentalGenerateTabAccess);
    }

    [API.APIDescription("The bounding box format of each model class that has one, by compat class ID.",
        "\"formats\": {\"moss-image\": \"moss-image\"}")]
    public static async Task<JObject> YabbeFormats(Session session)
    {
        JObject formats = [];
        foreach (T2IModelCompatClass compat in T2IModelClassSorter.CompatClasses.Values)
        {
            if (compat.BoundingBoxFormat is not null)
            {
                formats[compat.ID] = compat.BoundingBoxFormat.ID;
            }
        }
        return new() { ["formats"] = formats };
    }
}
