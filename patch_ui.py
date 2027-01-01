from pathlib import Path

p = Path("src/api_or_ui/ui.py")
text = p.read_text(encoding="utf-8")
old = '        subprocess.Popen([sys.executable, str(ROOT / "alert.py")], cwd=str(ROOT))\n'
new = ('        err = open(ROOT / "logs" / "alert_error.log", "w")\n'
       '        subprocess.Popen([sys.executable, str(ROOT / "alert.py")], cwd=str(ROOT), stderr=err)\n'
       '        st.toast("Alert chala diya")\n')
if old in text:
    p.write_text(text.replace(old, new), encoding="utf-8")
    print("Patch lag gaya")
else:
    print("Purani line nahi mili, ui.py dekhni padegi")