"""Draw an invented newspaper page and its OCR blocks, so the project can be tried without a real newspaper."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
# One text for each column. Some words are cut at a column break, as in a real newspaper.
FERRY = ["The harbour council said the new ferry timetable will begin next month. The first boat will leave at five in the morning, one hour earlier than now. Officials counted pas-",
         "sengers for six weeks before they made the change. Most people travelled before nine, and many boats left full. Two routes will also get an extra evening boat on Fridays.",
         "Dock workers asked for longer breaks because their day will start earlier. The council agreed and will hire twelve more people. Training begins at the old customs hall this week.",
         "Ticket prices will stay the same until summer. The council will study the new times after three months. It will then decide if the island route needs a third boat."]
GARDEN = ["Pupils at Hill Lane School won the city garden prize on Friday. They turned an empty car park into a vegetable garden. The judges praised the way the chil-",
          "dren collect rain from the roof to water the beds. The school will use the prize money to build a small greenhouse. Lunches already include their beans and carrots."]
BRIDGE = ["Repairs to the Mill Street bridge will finish a month early. Dry weather let the crews work every day since October. Cars can cross again from the second week of Jan-",
          "uary, the roads office said. Buses will return a few days later, after a safety check. The bridge had been closed since a crack was found last spring."]


def build():
    page, rows = np.full((720, 1240, 3), 255, np.uint8), []

    def put(label, x, y, width, text, scale, thick, step):
        """Write wrapped text and record its box."""
        lines, line = [], ""
        for word in text.replace("\n", " \n ").split(" "):
            trial = f"{line} {word}".strip()
            if word == "\n" or cv2.getTextSize(trial, cv2.FONT_HERSHEY_COMPLEX, scale, thick)[0][0] > width:
                lines.append(line)
                line = "" if word == "\n" else word
            else:
                line = trial
        lines.append(line)
        for i, t in enumerate(lines):
            cv2.putText(page, t, (x, y + int(step * (i + 0.8))), cv2.FONT_HERSHEY_COMPLEX, scale, (25, 25, 25), thick, cv2.LINE_AA)
        w = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_COMPLEX, scale, thick)[0][0] for t in lines)
        rows.append([len(rows), len(rows) + 1, label, x, y, x + (width if label == "text" and len(lines) > 3 else w),
                     y + step * len(lines), text])
        return y + step * len(lines)

    col, gap = 270, 30
    xs = [40 + i * (col + gap) for i in range(4)]
    y = put("doc_title", 40, 60, 1150, "Harbour ferries to start earlier next month", 1.9, 3, 74)
    top = put("text", 40, y + 14, 260, "Asha Verne\nPORT ELLIN", 0.5, 1, 22) + 14
    for i, x in enumerate(xs):
        put("text", x, top if i == 0 else y + 14, col, FERRY[i], 0.5, 1, 22)
    cv2.line(page, (40, 430), (1200, 430), (30, 30, 30), 2)
    for x, title, name, story in ((40, "School garden wins a city prize", "Tomas Reed\nNORTH QUAY", GARDEN),
                                  (640, "Bridge repair ends a month early", "Our Staff Reporter\nPORT ELLIN", BRIDGE)):
        y = put("doc_title", x, 460, 570, title, 1.15, 2, 48)
        top = put("text", x, y + 14, 260, name, 0.5, 1, 22) + 14
        put("text", x, top, col, story[0], 0.5, 1, 22)
        put("text", x + col + gap, y + 14, col, story[1], 0.5, 1, 22)
    return page, pd.DataFrame(rows, columns=["id", "order", "label", "x1", "y1", "x2", "y2", "text"])


if __name__ == "__main__":
    image, blocks = build()
    cv2.imwrite(str(HERE / "page.png"), image)
    blocks.to_csv(HERE / "blocks.csv", index=False)
    print("Saved", HERE / "page.png", "and", HERE / "blocks.csv")
