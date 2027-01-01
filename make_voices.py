import asyncio

import edge_tts
import numpy as np
import soundfile as sf

LINES = {
    "HIGH": [
        ("hi-IN-SwaraNeural", "खतरा! सांप से दूर रहिए। स्नेक रेस्क्यूअर को बुलाइए।"),
        ("en-IN-NeerjaNeural", "Danger! Stay away from the snake. Call a snake rescuer."),
    ],
    "UNKNOWN": [
        ("hi-IN-SwaraNeural", "सांप की पहचान पक्की नहीं है। इसे ज़हरीला मानकर दूर रहिए, और दूर से साफ फोटो लीजिए।"),
        ("en-IN-NeerjaNeural", "I am not sure about this one. Treat it as venomous and keep away. Take a clear photo from a distance."),
    ],
    "MODERATE": [
        ("hi-IN-SwaraNeural", "यह शायद ज़हरीला नहीं है, फिर भी दूर रहिए और इसे मारिए मत।"),
        ("en-IN-NeerjaNeural", "This is probably not venomous. Still keep your distance and do not kill it."),
    ],
    "LOW": [
        ("hi-IN-SwaraNeural", "खतरा कम है। फिर भी दूरी बनाए रखिए।"),
        ("en-IN-NeerjaNeural", "The risk is low. Still keep your distance."),
    ],
}


async def main():
    for level, parts in LINES.items():
        sounds = []
        rate = 24000
        for i, (voice, text) in enumerate(parts):
            name = "tmp_" + level + str(i) + ".mp3"
            await edge_tts.Communicate(text, voice, rate="+15%").save(name)
            data, rate = sf.read(name)
            sounds += [data, np.zeros(rate // 2)]
        sf.write("voice_" + level + ".wav", np.concatenate(sounds), rate, subtype="PCM_16")
        print("ban gaya:", level)


asyncio.run(main())