from django.contrib import admin
from .models import Branch, Course, Student,Attendance
# Register your models here.
admin.site.register(Branch)
admin.site.register(Course)
admin.site.register(Student)
admin.site.register(Attendance)
