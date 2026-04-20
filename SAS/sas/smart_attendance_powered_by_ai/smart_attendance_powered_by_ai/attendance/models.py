from django.db import models
from django.utils import timezone


class Branch(models.Model):
    name = models.CharField(max_length=100)

    def __str__(self):
        return self.name


class Course(models.Model):
    name = models.CharField(max_length=100)
    branch = models.ForeignKey(Branch, on_delete=models.CASCADE)

    def __str__(self):
        return f"{self.name} ({self.branch.name})"


class Student(models.Model):
    name = models.CharField(max_length=100)
    roll_no = models.CharField(max_length=50, unique=True)
    branch = models.ForeignKey(Branch, on_delete=models.CASCADE)
    course = models.ForeignKey(Course, on_delete=models.CASCADE)
    image = models.ImageField(upload_to='student_images/', null=True, blank=True)

    # ❌ OLD (REMOVE THIS)
    # face_encoding = models.BinaryField(null=True, blank=True)

    def __str__(self):
        return f"{self.name} - {self.roll_no}"


class FaceEncoding(models.Model):
    """
    Multiple face encodings per student
    (front, left, right, up, down angles)
    """
    student = models.ForeignKey(
        Student,
        on_delete=models.CASCADE,
        related_name='face_encodings'
    )
    encoding = models.BinaryField()
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Encoding - {self.student.roll_no}"


class Attendance(models.Model):
    student = models.ForeignKey(Student, on_delete=models.CASCADE)
    date = models.DateField(default=timezone.now)
    time = models.TimeField(auto_now_add=True)
    status = models.CharField(max_length=10, default='Present')

    class Meta:
        unique_together = ('student', 'date')

    def __str__(self):
        return f"{self.student.name} - {self.date} ({self.status})"