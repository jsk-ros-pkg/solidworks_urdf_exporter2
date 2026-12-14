# Export from a copy: sw2robot-pack

An assembly stores each of its parts as an absolute path. Copy the folder as
it sits and the copy still points at the original files, so opening it reads
the originals, and saving it could write to them. `sw2robot-pack` makes a copy
that points only at itself. Use it to:

- export a robot that lives on a shared or synced drive (Google Drive, a
  server) without touching the files there;
- hand a robot to another PC, where the original folders do not exist;
- keep a local copy of an assembly that is slow to open from the network, so
  that later exports start from local files.

| | |
| --- | --- |
| You need | Windows, SolidWorks, and `pip install sw2robot` |
| Reads | the assembly and every file it references; it never writes to them |
| Writes | one new, empty folder |

## 1. Pack an assembly

```powershell
sw2robot-pack "G:\Shared drives\Designs\robot\robot.SLDASM" -o C:\work\robot --allow-missing
```

A quadruped of 56 files on Google Drive, packed in 18 s:

```text
[pack] robot.SLDASM: 56 references
[pack] 2 of them are kept inside their parent assembly (imported or virtual) and travel with it
[pack] missing (left as stored): G:\マイドライブ\Dropbox\designs\common\circuit\A603_pcba.SLDASM
[pack] missing (left as stored): G:\マイドライブ\Dropbox\designs\common\circuit\MCADID0005216_3D-simplified.SLDPRT
[pack] copying 53 file(s)
[pack] 56 reference(s): all inside C:\work\robot, except the 2 missing
[pack] opened the copy: 144 component(s) load from the folder (18 suppressed, 20 inside their parent, 2 missing as in the source, 0 lightweight)
[pack] done: C:\work\robot\robot.SLDASM
```

Then export from the copy as usual:

```powershell
sw2urdf C:\work\robot\robot.SLDASM -o out -n robot
```

The command starts its own SolidWorks, or uses the one `$SOLIDWORKS_PID`
names. That SolidWorks must have no documents open: the copy needs them
closed, and closing a document throws away its unsaved edits, so
`sw2robot-pack` stops and asks you to close them instead.

## 2. What it does

1. It asks SolidWorks for every file the assembly references, at every level.
   It also opens the assembly read-only and reads where each component loads
   from, then closes it without saving: the dependency listing leaves out a
   reference stored on a drive this PC does not have (an assembly downloaded
   from a parts supplier often stores the supplier's `p:\temp\...` paths),
   while SolidWorks loads the part from beside the assembly.
2. It copies the whole tree with one `CopyDocument` call on the top
   assembly, given every old path and its new one, so SolidWorks writes every
   file and rewrites the references at every level in one pass. It then
   checks every planned file was written.
3. (Copying assembly by assembly instead recopies each sub-tree again for
   every level above it: 9 s against about 90 s for the quadruped below, and
   over two hours for a 272-file leg.)
4. It reads the copy's references back and requires every one to load from
   the folder, judged as SolidWorks does: from its stored path if that
   exists, else from the folder of the document that refers to it. A part's
   own external reference (a derived or inserted part) is no component, and a
   reference stored under a path this PC does not have is left out of the
   listing before the copy. When the copy names such a file and another
   spelling of its path exists here (`共有ドライブ` / `Shared drives`, an
   alias), that file is copied into the folder too, until nothing new turns
   up, and each copy that refers to it is pointed at it with
   `ReplaceReferencedDocument` (it stops if that does not take). Finally no
   stored path of the copy may name a file outside the folder in any form:
   the other Drive folder name, an alias, or another drive letter in use. A
   path that does not exist on this PC may exist on another, which would
   open the original first. Only references SolidWorks loads to open the
   referrer are fetched, rewritten and checked: an assembly's parts and
   sub-assemblies, and a part's parent part (base, derived, mirrored). A
   part's in-context assembly and an import source (`.par`, `.step`, ...)
   are not loaded on open. They still point at the original location, and
   are listed under `external_unloaded` and in one progress line. Toolbox parts (`SOLIDWORKS Data <year>\browser\`)
   stay in the library.
5. It opens the copy and requires every component to load from the folder.
   For this check it empties the *Referenced Documents* search folders
   (Tools > Options > File Locations) and puts them back afterwards: SolidWorks
   looks there before the copy's own folder, so a listed project folder
   would load the originals and the check would prove nothing.
   It opens the copy with `OpenDoc7` and *View only* off: above the Large
   Design Review threshold SolidWorks would otherwise open it view-only, where
   its components cannot be checked. Lightweight components are resolved
   first; one that stays lightweight but whose file is in the folder counts
   as loaded. A Toolbox part (stored under `SOLIDWORKS Data\browser\`)
   is reported, not refused: it comes from the Toolbox library on each PC.
   `--no-check` skips this step.

Components kept inside their parent assembly (a STEP imported into it, a
virtual component) need no copy. Their stored path points at a temporary
folder, `...\Temp\swx<number>\IC~~\` or `VC~~`, that SolidWorks fills
again from the parent each time it opens it, so that path never exists on
another PC. `sw2robot-pack` reports how many there are and leaves them in
the parent.

Everything goes into **one flat folder**. SolidWorks looks for a reference at
its stored path first and then in the folder of the document that refers to
it, so a flat folder still opens after you move or zip it.

Extracting an assembly in a packed folder (`sw2urdf`, `sw2urdf-extract`)
adds only that folder to the *Referenced Documents* search folders: not its
parent, not the parent's other folders (other packs, in a sweep), and not
the original folders of references the copy does not load. A part the pack
lacks stays missing, as in the source, instead of loading a same-named file
of another pack.

The last thing `sw2robot-pack` writes, once the copy has passed every check,
is a small marker file `.sw2robot-pack.json` in the folder: the source path,
the time and the counts of the report. An extract treats a folder with that
file as a pack. The marker moves with the folder, so a pack that is moved,
copied or unzipped elsewhere is still recognised; a refused pack has none.
A folder without the marker (packed before the marker existed, or laid out
by hand) is still recognised by its references when at least one is stored
in it and every one stored in it exists. Such a folder moved after packing
stores the old folder, so it is extracted like any project folder; pack it
again to give it the marker.

## 3. When it refuses

`sw2robot-pack` stops instead of making a copy that only looks complete.

| Message | Cause | What to do |
| --- | --- | --- |
| `is not empty` | the target folder has files in it | pick a new folder |
| `document(s) are open in this SolidWorks` | the SolidWorks it uses has documents open | close them, or let it start its own SolidWorks |
| `reference(s) are not on this PC` | the assembly refers to a file that is not at its stored path or at any alias | find the file, pass `--alias OLD=NEW`, or `--allow-missing` (both below) |
| `different files share a name` | the open assembly loads two different files with the same name, which SolidWorks should not do (see *Files with the same name* below) | rename one of them in SolidWorks first, and report it |
| `CopyDocument did not write` | SolidWorks skipped files of the copy | report it, with the assembly if you can |
| `opened view-only (Large Design Review)` | the copy could not be opened for editing | report it, with the SolidWorks version |
| `still references ... outside` / `did not load from` | the copy came out pointing at the originals | report it, with the assembly if you can |

### Files with the same name

Two references with the same name *and the same contents* are fine: the folder
gets one copy.

Two *different* files with the same name in different folders cannot both go
into one flat folder. SolidWorks has the same limit: it holds one open document
per file name, so when an assembly refers to both, every component of that
name loads the same one of them. `sw2robot-pack` copies that one, the file the
open source actually loads. It tells which one by the document SolidWorks holds
open under that name while the source is open, not by the components: a
component reports the file it refers to, so two components of one name can
report two different files. Every path of the other file is mapped to that
copy too, so a document that refers to it is rewritten into the folder. Given
both paths for one target, `CopyDocument` writes whichever it meets (the
left-out file, for 2 of 4 parts of a robot), so after the copy a kept part that
matches the left-out file byte for byte is replaced by the kept one. A kept
assembly whose own references match the left-out one's is copied again on its
own from the kept file; if that still does not match, `sw2robot-pack` stops.
The packed robot is then what the designer sees in SolidWorks. The other file
is reported, not copied:

```text
[pack] warning: G:\...\tail\unit\U.SLDASM is stood in for by G:\...\body\unit\U.SLDASM (the open source loads that one for every component of the name)
```

The result lists them under `stood_in`. Files that only a stood-in assembly
refers to are listed under `below_stood_in` and copied all the same: a kept
assembly may refer to a file of the same name under a path the listing never
showed, and SolidWorks then finds it by name in the folder. When no component loads either file
(both only under suppressed components, say), any of them is as good as the
other: the first by path is chosen, and if `CopyDocument` writes another one,
that one is kept instead. The warning names the file kept. When no single open document tells which file is loaded
and components refer to more than one, `sw2robot-pack` stops with
`different files share a name`.

### References beside the assembly

SolidWorks looks for a reference at its stored path, then in the folder of the
document that refers to it. `sw2robot-pack` does the same: a reference whose
stored path does not exist is copied from beside the assembly that refers to
it, and reported. The copy map names such a file by where it is now as well as
by its stored path, since the referencing assembly may store it under another
drive letter or Drive folder name. An assembly that `CopyDocument` still leaves
out is copied with a `CopyDocument` call of its own, which rewrites its
references; a byte copy would keep paths to the originals.

```text
[pack] 1 reference(s) are not at their stored path but beside the document that references them, where SolidWorks looks next: [...]
```

### References stored under another path

A reference is stored as the path it had when the assembly was saved. When the
file is now somewhere else, give the old and new prefix:

```powershell
sw2robot-pack D:\robot\robot.SLDASM -o C:\work\robot --alias "D:\old_server\=E:\cad\"
```

Each alias is tried in both directions. Google Drive for desktop needs none:
it names its top folders in the user's language (`Shared drives` /
`共有ドライブ`, `My Drive` / `マイドライブ`), and `sw2robot-pack` tries both names
by itself.

### References that are nowhere

Assemblies often keep a reference to a file only its author ever had: a part
in another user's temporary folder (`C:\Users\<name>\AppData\Local\Temp\swx...`,
left by an imported STEP), or a folder that has since moved. SolidWorks
cannot load these from the source either. `--allow-missing` copies everything
else and lists them:

```text
[pack] missing (left as stored): C:\Users\someone\AppData\Local\Temp\swx8964\IC~~\camera.stp.SLDASM
```

The copy then opens as complete as the source does. These listed paths are
the only references the copy may still hold outside its folder; any other
one stops `sw2robot-pack` as before.

## 4. What does not come along

- **Appearance images.** An appearance stores its image by absolute path, so
  textured parts open plain-coloured on another PC. Geometry, mass and mates
  are unaffected.
- **Files the assembly does not reference**: drawings, notes, STEP exports.

## 5. From Python

```python
from sw2robot.exporter.pack import pack
from sw2robot.exporter.swcom import SolidWorks

with SolidWorks() as sw:
    report = pack(sw.app, r"G:\Shared drives\Designs\robot\robot.SLDASM",
                  r"C:\work\robot")
print(report["document"], report["components"])
```

`pack` raises `PackError` with the same messages as the command.
