from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('register/', views.register_student, name='register_student'),
    path('mark_attendance/', views.mark_attendance, name='mark_attendance'),
    path('video_feed/', views.video_stream, name='video_feed'),
    path('detect-face/', views.detect_face, name='detect_face'),
    path('present-list/', views.present_list, name='present_list'),
    path('about/', views.about, name='about'),
    path('accuracy/', views.test_accuracy, name='accuracy'),
    path('save-verification-photo/', views.save_verification_photo, name='save_verification_photo'),
    path('save-attendance-photo/', views.save_attendance_photo, name='save_attendance_photo'),
    path('ask-ai/', views.ask_ai, name='ask_ai'),
]
