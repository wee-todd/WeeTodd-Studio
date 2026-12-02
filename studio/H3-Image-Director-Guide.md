# Directing still images in WeeTodd Image Studio

A good brief lets you decide whether the picture came out right. “A moody workshop” leaves room for a beautiful image of the wrong thing. “A locksmith lifts one brass key from a tray. We see the teeth clear the tray rim, with the drawer blurred behind the hand” gives you something specific to look for. Give the director that kind of evidence for the parts of the picture you care about. Let it fill in the rest.

## Choose what you want from this turn

| What you need | What to do in Image Studio |
| --- | --- |
| An image from an idea | Set the canvas beside the composer. Detach any pictures left over from a previous edit. Ask the director to generate one still. |
| Help writing a prompt | Ask for a draft or alternatives and say “reply with text only.” Decide which proposal to render. |
| An answer about an image | Attach the picture to the current turn and ask a specific visual question. For a comparison, attach both pictures in a stated order. |
| A change to a picture | Attach the image you want to change. Identify the target and the features that should survive the change. |
| A variation of a finished take | Open **Generate again** on its conversation card. Edit the actual H3 prompt, seed, pictures or canvas and generate a new take. |
| A visual review of a take | Open the finished image and choose **Discuss in chat**. Check its slot and edit the suggested question before sending. |

The project library holds images across chats. A chat turn uses up to **four selected pictures**, in the order shown beside their roles. A previous answer can supply context, but if its image matters to your question, select the image again. To compare two generations, attach the earlier and later takes and identify which is which. The **Generations** section jumps to the original take. See the operating guide for project, library and export controls. [WeeTodd Image Studio](H3-Image-Studio.md)

## Build a text-to-image brief

Start with the intended use, the most important thing in the frame and one decision about composition. A book cover might need an uninterrupted band above a face. A catalog image may need both ends of the tool in frame. A documentary photograph may need to catch the subject looking away. Each decision leads to different framing, even when the subject is identical.

**Set the canvas in the app.** Choose a ratio that leaves space for the work. Describe the placement inside that shape. A poster depicted on a wall can be rectangular inside a square photograph. A grid with six panels can fill a landscape or a portrait canvas. Write the grid as rows and columns and give the reading order. For related views, choose a common coordinate system and keep track of which side of the object faces the viewer.

**Make the action visible.** Pick one instant. Identify the supporting surface, which parts touch, where the person is looking and any important occlusion. “The hand is just above the key” and “the key hangs between thumb and forefinger” are different pictures. Use screen-left or screen-right for things the viewer must locate. If you mean a person’s own left hand, name the hand and say which way the body faces.

**Put detail where it earns its space.** A portrait may benefit from one broad light source and one point of focus. A technical diagram benefits from meaningful labels and clear line endings. A two-ink illustration needs the dark shapes, the paper showing through and the shadow treatment. Camera equipment and skin texture do little for a paper cutout. If a short brief already settles every visual choice, the finished prompt can be short.

**Place words on a surface.** Quote each literal string, including punctuation, case, accents and spaces. Name its location, its reading order and its relative size. Put operational instructions such as “align left” outside those quotes. For a scene without writing, describe the available surfaces as unlettered. For an edit, protect text elsewhere in the base picture. MiniMax’s two writing references cover both finished layouts and source-based transformations. [Text-to-image reference](https://github.com/MiniMax-AI/MiniMax-H3-Image/blob/main/skills/h3-image-prompt-writing/references/t2i-en.txt) · [Edit reference](https://github.com/MiniMax-AI/MiniMax-H3-Image/blob/main/skills/h3-image-prompt-writing/references/edit-en.txt)

### A phone photograph

> Generate a vertical phone photograph of a bicycle mechanic finding a small puncture. One wheel stands upright in a shallow tub. At the lower left, the mechanic’s fingers press the tire beneath the water. A short trail of bubbles rises directly above the submerged patch. The camera looks down past one shoulder from close range. The near sleeve clips the right edge. Gray daylight from the open door catches the bubbles, while the spokes behind them stay a little soft. The frame contains no writing.

The sleeve tells you where the photographer stood. The bubbles give the viewer a reason to look at the fingers. If the result resembles an advertisement, try one compositional change such as moving the wheel off center and letting part of it run out of frame. Adding simulated scratches, blur and grain all at once makes it difficult to tell which change helped.

### A painting or printed illustration

> Make a horizontal woodcut illustration of one heron stepping off a low bank. Its planted foot grips the bank at left. Its raised foot breaks the water at center. A wide band of water occupies the right half. Use blue-black and burnt orange inks on warm unprinted paper. Short parallel cuts describe the wing feathers. Long sparse cuts mark the water. The reflection breaks at the raised foot. Leave the page unlettered.

Inspect the print at thumbnail size. Can you still distinguish the feet, the bank and the reflection? If it acquires glossy photographic lighting, describe how the print makes its brightest highlight, such as one uninked cut along the beak. A concrete mark often repairs the medium more effectively than repeating the style name.

### A product photograph and a campaign variation

> Make a square catalog photograph of one folding field stool, open on a pale seamless floor. Show the entire stool from a low three-quarter angle. The two crossed oak supports meet at a visible brass pin. The canvas seat sags slightly between the rails. A broad light from upper right reveals the weave and throws a single soft shadow leftward. Leave clear space around all four feet. The stool and backdrop carry no lettering.

First check that the joints connect and all feet meet the same floor plane. For a surreal campaign variation, keep the stool recognizable while changing one visual premise, for example a floor made of pale flocked paper folded into hills. Include the desired crop and where the stool bears weight. If you are using an approved product, attach its photograph and assign it the product role. Tiny packaging copy and brand geometry deserve inspection against the source at the final delivery size. Two providers show their own product setups and the defects they checked. [Wiro product examples](https://wiro.ai/blog/minimax-h3-image-prompts/) · [Atlas Cloud campaign examples](https://www.atlascloud.ai/blog/tips/minimax-h3-image-surreal-advertising-visuals)

### A poster with exact type

> Generate a portrait poster for a fictional night ferry. Across the upper quarter, set “FERRY AFTER DARK” in large condensed capitals. On the next line set “Quai n° 4” at half that height. At center, a single white wake cuts into a navy field from the lower right. In the bottom margin print “21:10 • vendredi” in small, evenly spaced type. Use navy ink and the paper white throughout. These three lines are the complete printed copy.

First read it from across the room. Then inspect the actual characters, especially the degree sign, bullet, time, case and space before the numeral. If the top line wraps, give it more of the width or reduce its relative size. If the wording changes, regenerate with the complete replacement line and its position. If exact copy is mandatory for delivery, proofread the exported master or set the final type in a layout editor.

### A chart with checkable numbers

> Generate a landscape data card for an invented print studio. Title it “Sample print run”. Plot three vertical bars, left to right, labeled “Mon”, “Tue”, “Wed”, with values 12, 18, 6. Begin all bars on the same baseline. Label the vertical axis “Sheets” and show ticks “0”, “6”, “12”, “18”. Place the value above each bar. Use a dark green fill, simple horizontal guides and a pale background. In the footer print “Illustrative data”.

For this example Tuesday is one and a half times Monday, and three times Wednesday. A correct number floating over a bar of the wrong height still makes a wrong chart. For real data, supply values, units, categories, time range and any relevant rounding rule. Calculate derived values before asking for the image. If a number is missing, ask the director to draft the layout with that dependency identified or supply the number first. For published quantitative work, verify each mark against the dataset and use a plotting tool when exact geometry is required.

### Grids, diagrams and paired views

Give each region something concrete to show. For example, request a two-row, three-column workshop guide for threading a desk loom. Supply the six stage titles and the starting and ending position of the thread in each panel. Define which rail stays uppermost across all six views. For a scientific diagram, identify both endpoints of each arrow and write the exact label next to it. If a continuous process is split across panels, verify that each panel begins where the preceding one ended.

## Direct an edit with ordered pictures

Start by deciding which picture establishes the scene. In the library, attach that picture and any donors. Inspect the numbered slots. Describe the useful scope of each source in its role field, such as “table, camera and wall” or “glaze color only.” A picture can contribute two independent things. The same item can also appear in two pictures, for instance a front and a side view of the same product. Name both slots when both are evidence for that one design.

In a finished edit prompt, `<Picture 1>` through `<Picture 4>` name the attachments. A `<Subject N>` can name a particular part, person or property you want to track. Subject numbers are names inside the prompt. They do not select more files. Use them when they keep a complex exchange intelligible. Ordinary language suffices for asking the director to do a small edit.

| Relationship | What to specify | Example |
| --- | --- | --- |
| Full preservation | Define a scope whose position, appearance and role can all persist. | The framed drawing on a distant wall stays fixed through a foreground repair. The publisher’s literal form is `<Subject 1> is fully preserved.` |
| Partial preservation | Identify the retained traits and the permitted change. | The chair keeps its frame and seat dimensions. Its angle changes to face the desk. |
| Exact attribute transfer | Identify one source property and the object receiving it. | Apply the photographed swatch’s exact thread color to the seat webbing. Its weave still belongs to the seat. |
| Loose visual influence | Name a quality that can adapt. | Borrow the rhythm of broad horizontal marks from a landscape for the clouds in a different scene. |
| Removal, movement or copying | State the final number and location of instances and what is exposed. | Move the box to the far shelf. Continuous bare wood fills the original footprint. |

These relationships resolve common contradictions. An object turned toward the camera has changed orientation, even if its shape and material are retained. A hand relit to match the room has changed illumination. An umbrella cannot be fully preserved if its canopy receives a new print. In the last case, keep the handle and shaft fixed, identify the canopy separately, and describe how the print follows its panels. MiniMax’s edit guide gives precise rules for this scope and for transcribing readable data before changing it. [Publisher’s edit grammar](https://github.com/MiniMax-AI/MiniMax-H3-Image/blob/main/skills/h3-image-prompt-writing/references/edit-en.txt)

### One picture, one repair

Suppose a photograph shows a navy satchel on a bench, a paper ticket beside it, and a scuff on the wall above the bench. Attach the photograph in the first slot. In chat ask for a wall repair and specify the ticket and bag as protected contents.

> The target is the photograph in <Picture 1> after a small wall repair. The pale scuff directly above the bench has been filled with wall paint matching the area around it. The plaster grain and the fall of window light continue across that spot. Keep the satchel, bench, ticket, lettering and camera crop as photographed.

Inspect the repaired patch edge, then compare the ticket and bag against the original. If a new label appears, narrow the sentence about the repair to the scuff’s location and height. Leave the label out of any instruction about repainting.

For a lettering repair, give the position and the exact replacement. For example, on a three-line sign reading “NORTH PIER”, “GATE 04” and “OPEN 08:30”, ask to change only the middle numeral to “07”. Check that the expanded prompt gives the complete middle line as “GATE 07” and preserves the top and bottom lines. If lettering is too small to read, supply the exact words in chat. Zoom in on the finished image to check the digits and punctuation.

### Two pictures, conflicting cues

Imagine a donor photographed against orange velvet but only its metal surface is wanted. Put the base scene first and write “hammered metal finish only” on the donor. Establish who decides the silhouette, position and lighting. If the designer really wants both a matte finish and a recognizable bright metal reflection across the *entire* surface, settle which look has priority or place the two finishes on different parts.

> The desk lamp in <Picture 1> supplies the oval shade, stem, base, camera position and room. <Picture 2> supplies the shallow hammered pattern of its metal surface. The target is the original desk scene with that pattern applied only to the shade exterior. The oval rim keeps its original contour. Small highlights follow the room’s window light across the hammer marks. Retain the stem, base and desk surface.

A donor’s background should disappear when the brief assigns it only a surface property. If a velvet curtain appears in the room, inspect the actual H3 prompt for any wording that imports the donor’s setting.

### Four pictures, one composed image

Suppose the four selected pictures show a clock repair bench, a green field radio, a woven strap and a close-up of ochre fabric. Set the project’s active roles as follows.

| Slot | Role for this turn |
| --- | --- |
| 1 | Bench and wall, camera height, light direction. The central working area will receive an object. |
| 2 | The field radio, including body shape, handle, dial and readable face markings. |
| 3 | The strap’s woven construction and buckle. Use it as the carrying strap for the radio. |
| 4 | Exact textile color only, applied to the woven strap. |

> The bench scene in <Picture 1> establishes the frame and room. The radio from <Picture 2> is <Subject 1>. The strap and buckle from <Picture 3> are <Subject 2>. The textile color in <Picture 4> is <Subject 3>. The target image shows one <Subject 1> resting front-forward in the central working area, with its feet touching the bench. Its body, dial layout and face markings follow the radio source. Its scale, contact shadow and highlights fit the room. <Subject 2> connects at the radio’s carrying points and falls in one relaxed loop on the bench to the right. Its webbing takes the exact color of <Subject 3>. Preserve the photographed buckle finish. Keep the wall fixtures, bench edges and framing of <Picture 1>.

Review the radio before the strap. If a second radio appears, repair its count and remove wording that invites the donor scene into the frame. If the strap carries the donor fabric’s print, restrict its borrowed scope to color and reinstate the weave belonging to picture 3. If the model cannot resolve a tiny marking, provide its exact wording or a readable crop as a reference on a separate repair turn.

## Use vision to review a take

An effective review question identifies the evidence that would settle it. “Does this look good?” invites a general opinion. “Which marker is taller, and do the printed values agree with the bar heights?” gives the director a measurable comparison. Role text can explain what should be present. Ask the director to distinguish that intention from what it can actually see.

| Review | Try asking the director |
| --- | --- |
| Inspect one image | “Describe where each visible foot meets the floor in picture 1. Identify any contact point hidden by the shadow.” |
| Compare two takes | “Picture 1 is the approved product photo. Picture 2 is the proposed edit. Compare the handle outline, dial position and lettering. For anything cropped or too small, say so.” |
| Check exact copy | “Read the top two lines separately. Keep the case, accent marks and symbols you can see. Name which characters you cannot resolve.” |
| Inspect a change | “List the visible differences outside the wall repair between the first and second pictures. Group them by wall, bag and ticket.” |
| Improve the brief without rendering | “From the two attached pictures, identify the first failed constraint. Write one replacement prompt sentence for that problem. Reply with text only.” |

**Walk through a two-picture review.** Open an approved stool photo, choose **Discuss in chat**, then add the proposed catalog image as the second reference. Replace the draft question with “Check the visible supports and handle in both pictures. Tell me which details match and which are hidden.” If the answer says the rear feet are hidden, treat those feet as unknown. You can still decide whether the visible brass pin and the front rails agree. For a repair, ask for a text-only sentence that fixes the first visible mismatch, then use that sentence in the generation prompt or request the revised image in a new turn. A question in the composer is editable until you send it.

At thumbnail size, judge composition, counts, silhouette and whether the intended action reads. At normal viewing size, examine contact, camera direction, subject continuity and lighting. At the intended delivery size, inspect type, accents, fabric edges, small markings and chart geometry. A scaled visual input can lose detail. If the lettering is too small, crop the original more tightly, attach that crop and identify it as a detail view of the same object. A plausible transcription still needs comparison with the original. [Atlas Cloud’s photo inspections](https://www.atlascloud.ai/blog/tips/minimax-h3-image-photorealistic-imagery) · [ImagesArt’s edit comparisons](https://imagesart.ai/blog/minimax-h3-image-edit-guide)

## Repair the first failed constraint

Click the image on the generation card and inspect **Prompt** before you rerun anything. Compare the exact prompt and ordered pictures with the brief. A missing role calls for a different repair than a clearly specified role that the renderer did not follow. **Generate again** opens the actual prompt and settings. Keep the seed, canvas, render mode and pictures fixed to compare one wording change. Choose a new seed when you want another composition under the same brief. For a localized correction to an approved image, **Use as reference** makes that image a source in the next turn.

| What you see | What to try next |
| --- | --- |
| The result has the right objects but the wrong action | Write one sentence describing the point of contact and its visible consequence. Make sure the chosen angle shows it. |
| Identity, clothing or color leaks between donors | Give each relevant property an owner. Drop an unused reference for this pass. Verify the displayed attachment order. |
| A character changes between panels | List an inventory of fixed details and describe each panel’s change in viewpoint. Start a fresh variant from the approved original if successive edits drift. |
| A new backdrop changes a product’s shape | Base the edit on the approved product photo. Name the silhouette and construction details to retain. Allow only the shadow and lighting adjustments needed for its new position. |
| A sign gains extra text or misspells a line | Supply the whole final line and the surface that carries it. Make room for it in the composition. Inspect the final export at delivery size. |
| A chart looks professional but reports the wrong values | Check the labels, baseline and ratios separately. Correct the first inconsistency or replace the graph with a deterministic plot for final use. |
| A face looks unnaturally harsh | Compare the original source and the output at the same display scale. Test a softer source of light first. Check whether the prompt requested intense surface detail. Repeated artifacts across controlled tests may originate in the rendering stack. |
| An upscaled image is sharp but lacks the intended feature | Inspect the native image and native render dimensions. If the feature is already absent, enlarge it in the composition or increase the native source size before evaluating the upscale. |

For a series, bookmark the approved generation prompt, keep the approved take and reuse its original reference set. Write the next change as a single observable difference. If you switch both canvas and seed, reserve that comparison for exploring alternatives. You can return to the earlier take’s card whenever you need a controlled comparison.

## Which sources apply to which workflow?

MiniMax’s skill index links the two publisher recipes. Its API guide describes the hosted system, including enhancement and output controls. ComfyUI documents its own templates, checkpoints and optional adapter. For this app’s actual reference count, render settings, project behavior and available controls, use the WeeTodd operating guide. [MiniMax skill index](https://github.com/MiniMax-AI/MiniMax-H3-Image/blob/main/skills/README.md) · [MiniMax API](https://platform.minimax.io/docs/guides/image-generation) · [ComfyUI templates](https://docs.comfy.org/tutorials/image/minimax/minimax-h3-image) · [WeeTodd operating guide](H3-Image-Studio.md)

The following readings offer prompts to compare and pictures to inspect. Their output examples were made or reported in their respective workflows.

- **Frame a photograph.** OpenArt breaks down camera height, depth and lighting. Pixel Dojo pairs its prompts with examples. Brian Lovett discusses several of the same examples from a photographer’s perspective. [OpenArt](https://openart.ai/blog/minimax-h3-image-prompt-guide/) · [Pixel Dojo](https://pixeldojo.ai/guides/minimax-h3-image-prompting-guide) · [Brian Lovett](https://dev.to/brianlovett/minimax-h3-image-prompts-for-photos-that-look-like-someone-took-them-2ame)
- **Design a reference comparison.** The MiniMax3.com article assigns source responsibilities and revises the first failed property. Eachlabs describes its own localized packaging edit using the original asset for each language. [Multi-reference examples](https://minimax3.com/blog/minimax-h3-image-multiple-reference-images) · [Eachlabs use cases](https://www.eachlabs.ai/blog/minimax-h3-image-use-cases)
- **Exercise typography and layout.** Luxe Prompting’s exercises include a recipe poster and a product series. Pixazo illustrates the publisher’s method with contact and data-card examples. [Luxe Prompting](https://luxeprompting.com/p/minimax-h3-image-prompts) · [Pixazo](https://www.pixazo.ai/blog/minimax-h3-image-prompt-guide)
- **Compare deliverables.** Morphic’s collection spans fashion, game art and diagrams. Eachlabs identifies which examples it tested. Mage illustrates complete scenes, exact lettering and edits. [Morphic prompt collection](https://morphic.com/resources/prompts/minimax-h3-image-prompts) · [Eachlabs prompt tests](https://www.eachlabs.ai/blog/minimax-h3-image-prompts) · [Mage guide](https://www.mage.space/models/minimax-h3-image/prompting-guide)
