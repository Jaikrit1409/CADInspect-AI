# Mounting-site annotation review

From the repository root in Windows PowerShell, run:

```powershell
.\.venv\Scripts\python.exe -m http.server 8765 --bind 127.0.0.1 --directory outputs/step7c/annotation
```

In a second PowerShell window, run:

```powershell
Start-Process 'http://127.0.0.1:8765/'
```

For the portable ZIP, extract it into a folder and start the same server with an installed Python 3:

```powershell
Set-Location -LiteralPath 'C:\path\to\extracted-review'
py -3 -m http.server 8765 --bind 127.0.0.1
```

Use the case menu to switch between the six reviewed development cases, fourteen blank pilot cases, and four unverified comparisons. Work from the unmarked photograph. Scroll to zoom, use **Pan** to drag, and use **100%** for one photograph pixel per CSS pixel. The CAD crop and exact binary stencil are reference assets. The dashed cyan box is the optional approximate CAD projection. Orange marks record your observations. Compare sites only when their physical identities can be established independently.

Use **Mark center** and click the independently located mounting center. Use **Draw box** and drag for a visible PRESENT component. The origin is the top-left original photograph pixel, x increases rightward and y downward, and the bounding box maxima are exclusive. Record the reviewer and the source of verification. Verify coordinates only when you can independently establish them. Leave unresolved coordinates blank. The six loaded statuses are protected development labels.

Use **Undo** to restore the preceding edit and **Reset** to restore imported or original values. Export JSON before closing the tab. To continue, import the saved JSON into a fresh session. Imports fill blank fields and preserve conflicting existing rows. All processing is local. Stop the server with Ctrl+C.
