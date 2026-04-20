from django import forms
from .models import Student, Branch, Course


class StudentForm(forms.ModelForm):
    """
    Student basic details form.
    Face images are handled separately via webcam (image_data[]).
    """

    class Meta:
        model = Student
        fields = ['name', 'roll_no', 'branch', 'course']
        widgets = {
            'name': forms.TextInput(attrs={
                'class': 'form-control',
                'placeholder': 'Enter student name'
            }),
            'roll_no': forms.TextInput(attrs={
                'class': 'form-control',
                'placeholder': 'Enter roll number'
            }),
            'branch': forms.Select(attrs={'class': 'form-select'}),
            'course': forms.Select(attrs={'class': 'form-select'}),
        }

    def clean(self):
        """
        Extra safety validation.
        Ensures basic student data is valid.
        (Face image count validation is handled in views.py)
        """
        cleaned_data = super().clean()

        name = cleaned_data.get('name')
        roll_no = cleaned_data.get('roll_no')

        if name and len(name) < 3:
            raise forms.ValidationError("Student name must be at least 3 characters long.")

        if roll_no and len(roll_no) < 3:
            raise forms.ValidationError("Roll number is too short.")

        return cleaned_data