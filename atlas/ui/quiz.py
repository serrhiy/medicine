"""Quiz window: a random specimen photo, four answer buttons, statistics of mistakes."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget

from ..trainer import Question, Quiz
from . import strings as S


class QuizWindow(QDialog):
    def __init__(self, quiz: Quiz, parent: QWidget | None = None):
        super().__init__(parent)
        self.quiz = quiz
        self.question: Question | None = None
        self.answered = False
        self.setWindowTitle(S.QUIZ_TITLE)
        self.setMinimumWidth(620)
        lay = QVBoxLayout(self)
        self.image = QLabel()
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image.setMinimumHeight(360)
        lay.addWidget(self.image)
        self.feedback = QLabel()
        self.feedback.setWordWrap(True)
        self.feedback.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.feedback.setStyleSheet("font-size: 14px; font-weight: 600;")
        lay.addWidget(self.feedback)
        self.buttons_box = QVBoxLayout()
        lay.addLayout(self.buttons_box)
        bottom = QHBoxLayout()
        self.score = QLabel()
        self.stats_btn = QPushButton(S.QUIZ_STATS)
        self.stats_btn.clicked.connect(self.show_stats)
        self.next_btn = QPushButton(S.QUIZ_NEXT)
        self.next_btn.clicked.connect(self.next)
        bottom.addWidget(self.score, 1)
        bottom.addWidget(self.stats_btn)
        bottom.addWidget(self.next_btn)
        lay.addLayout(bottom)
        self.option_buttons: list[QPushButton] = []
        self.next()

    def next(self) -> None:
        self.question = self.quiz.next_question()
        self.answered = False
        pm = QPixmap(self.question.image)
        self.image.setPixmap(pm.scaled(600, 400, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        self.feedback.setText("")
        for b in self.option_buttons:
            b.deleteLater()
        self.option_buttons = []
        for e in self.question.options:
            b = QPushButton(e.title)
            b.setStyleSheet("text-align: left; padding: 6px;")
            b.clicked.connect(lambda _=False, ent=e, btn=b: self.choose(ent, btn))
            self.buttons_box.addWidget(b)
            self.option_buttons.append(b)
        self._update_score()

    def choose(self, entry, button: QPushButton) -> bool:
        if self.answered or self.question is None:
            return False
        self.answered = True
        ok = self.quiz.answer(self.question, entry)
        for b, e in zip(self.option_buttons, self.question.options, strict=True):
            if e.id == self.question.entry.id:
                b.setStyleSheet("text-align: left; padding: 6px; background: #c8f0c8;")
            elif b is button:
                b.setStyleSheet("text-align: left; padding: 6px; background: #f6c6c6;")
        self.feedback.setText(S.QUIZ_CORRECT if ok else S.QUIZ_WRONG.format(title=self.question.entry.title))
        self._update_score()
        return ok

    def _update_score(self) -> None:
        n, ok = self.quiz.stats.totals()
        self.score.setText(f"Відповідей: {n}, правильних: {ok}" + (f" ({100 * ok / n:.0f}%)" if n else ""))

    def show_stats(self) -> None:
        rows = self.quiz.stats.most_missed(12)
        if not rows:
            text = "Помилок ще немає."
        else:
            text = "\n".join(f"{self.quiz.catalog.get(eid).title}: помилок {w} з {n}" for eid, w, n in rows)
        QMessageBox.information(self, S.QUIZ_STATS, text)
