from django import forms
from django.contrib.auth.forms import AuthenticationForm, UserCreationForm
from django.contrib.auth.models import User

from checker.models import (
    ASSIGNMENT_TYPE_CHOICES,
    Assignment,
    Course,
    CourseAnnouncement,
    ROLE_CHOICES,
    ScoringConfig,
    Submission,
    TeachingClass,
)


class StyledFormMixin(object):
    def apply_classes(self):
        for name, field in self.fields.items():
            if isinstance(field.widget, forms.CheckboxInput):
                field.widget.attrs['class'] = 'form-check-input'
                continue
            existing = field.widget.attrs.get('class', '')
            field.widget.attrs['class'] = (existing + ' form-control').strip()


class LoginForm(AuthenticationForm, StyledFormMixin):
    def __init__(self, *args, **kwargs):
        super(LoginForm, self).__init__(*args, **kwargs)
        self.fields['username'].label = '用户名'
        self.fields['password'].label = '密码'
        self.apply_classes()


class RegisterForm(UserCreationForm, StyledFormMixin):
    role = forms.ChoiceField(label='角色', choices=ROLE_CHOICES)

    class Meta:
        model = User
        fields = ('username', 'role', 'password1', 'password2')

    def __init__(self, *args, **kwargs):
        super(RegisterForm, self).__init__(*args, **kwargs)
        self.fields['username'].label = '用户名'
        self.fields['password1'].label = '密码'
        self.fields['password2'].label = '确认密码'
        self.fields['password1'].help_text = '系统不强制复杂度规则，便于快速演示与测试。'
        self.fields['password2'].help_text = '再次输入相同密码即可完成注册。'
        self.apply_classes()

    def save(self, commit=True):
        user = super(RegisterForm, self).save(commit=False)
        if commit:
            user.save()
            profile = user.profile
            profile.role = self.cleaned_data['role']
            profile.save()
        return user


class UserManageForm(forms.ModelForm, StyledFormMixin):
    role = forms.ChoiceField(label='角色', choices=ROLE_CHOICES)

    class Meta:
        model = User
        fields = ('username',)
        labels = {'username': '用户名'}

    def __init__(self, *args, **kwargs):
        super(UserManageForm, self).__init__(*args, **kwargs)
        if self.instance and self.instance.pk:
            self.fields['role'].initial = self.instance.profile.role
        self.apply_classes()

    def save(self, commit=True):
        user = super(UserManageForm, self).save(commit=commit)
        if commit:
            user.profile.role = self.cleaned_data['role']
            user.profile.save()
        return user


class CourseForm(forms.ModelForm, StyledFormMixin):
    class Meta:
        model = Course
        fields = ('name', 'code', 'semester', 'teaching_class', 'description', 'status')
        labels = {
            'name': '课程名称',
            'code': '课程代码',
            'semester': '开课学期',
            'teaching_class': '所属班级',
            'description': '课程说明',
            'status': '课程状态',
        }
        widgets = {'description': forms.Textarea(attrs={'rows': 4})}

    def __init__(self, *args, **kwargs):
        teacher = kwargs.pop('teacher', None)
        super(CourseForm, self).__init__(*args, **kwargs)
        if teacher is not None:
            self.fields['teaching_class'].queryset = TeachingClass.objects.filter(teacher=teacher).order_by('-created_at')
        self.fields['teaching_class'].required = False
        self.apply_classes()


class JoinCourseForm(forms.Form, StyledFormMixin):
    code = forms.CharField(label='课程代码', max_length=20)

    def __init__(self, *args, **kwargs):
        super(JoinCourseForm, self).__init__(*args, **kwargs)
        self.apply_classes()


class AssignmentForm(forms.ModelForm, StyledFormMixin):
    due_at = forms.DateTimeField(
        label='截止时间',
        required=False,
        widget=forms.DateTimeInput(attrs={'type': 'datetime-local'}),
        input_formats=['%Y-%m-%dT%H:%M'],
    )

    class Meta:
        model = Assignment
        fields = (
            'title',
            'description',
            'expected_type',
            'similarity_threshold',
            'allow_late_submission',
            'max_file_size_mb',
            'check_notes',
            'due_at',
        )
        labels = {
            'title': '作业标题',
            'description': '作业说明',
            'expected_type': '作业类型',
            'similarity_threshold': '预警阈值',
            'allow_late_submission': '允许逾期提交',
            'max_file_size_mb': '单文件大小上限(MB)',
            'check_notes': '查重备注',
        }
        widgets = {
            'description': forms.Textarea(attrs={'rows': 4}),
            'expected_type': forms.Select(choices=ASSIGNMENT_TYPE_CHOICES),
        }

    def __init__(self, *args, **kwargs):
        super(AssignmentForm, self).__init__(*args, **kwargs)
        self.apply_classes()


class SubmissionForm(forms.ModelForm, StyledFormMixin):
    class Meta:
        model = Submission
        fields = ('file',)
        labels = {'file': '上传文件'}

    def __init__(self, *args, **kwargs):
        self.assignment = kwargs.pop('assignment', None)
        super(SubmissionForm, self).__init__(*args, **kwargs)
        self.apply_classes()

    def clean_file(self):
        uploaded = self.cleaned_data['file']
        limit_mb = self.assignment.max_file_size_mb if self.assignment else 10
        if uploaded.size > limit_mb * 1024 * 1024:
            raise forms.ValidationError('文件不能超过 %sMB。' % limit_mb)
        return uploaded


class CourseAnnouncementForm(forms.ModelForm, StyledFormMixin):
    class Meta:
        model = CourseAnnouncement
        fields = ('title', 'content')
        labels = {'title': '公告标题', 'content': '公告内容'}
        widgets = {'content': forms.Textarea(attrs={'rows': 5})}

    def __init__(self, *args, **kwargs):
        super(CourseAnnouncementForm, self).__init__(*args, **kwargs)
        self.apply_classes()


class SubmissionGradeForm(forms.ModelForm, StyledFormMixin):
    class Meta:
        model = Submission
        fields = ('score', 'teacher_comment')
        labels = {'score': '成绩', 'teacher_comment': '教师评语'}
        widgets = {'teacher_comment': forms.Textarea(attrs={'rows': 5})}

    def __init__(self, *args, **kwargs):
        super(SubmissionGradeForm, self).__init__(*args, **kwargs)
        self.apply_classes()


class TeachingClassForm(forms.ModelForm, StyledFormMixin):
    class Meta:
        model = TeachingClass
        fields = ('name', 'code', 'description')
        labels = {'name': '班级名称', 'code': '班级代码', 'description': '班级说明'}
        widgets = {'description': forms.Textarea(attrs={'rows': 4})}

    def __init__(self, *args, **kwargs):
        super(TeachingClassForm, self).__init__(*args, **kwargs)
        self.apply_classes()


class AddClassMemberForm(forms.Form, StyledFormMixin):
    students = forms.ModelMultipleChoiceField(
        label='选择学生',
        queryset=User.objects.none(),
        widget=forms.SelectMultiple(attrs={'size': 10}),
        required=True,
    )

    def __init__(self, *args, **kwargs):
        students = kwargs.pop('students', None)
        super(AddClassMemberForm, self).__init__(*args, **kwargs)
        if students is not None:
            self.fields['students'].queryset = students
        self.apply_classes()


class AddClassCourseForm(forms.Form, StyledFormMixin):
    courses = forms.ModelMultipleChoiceField(
        label='关联课程',
        queryset=Course.objects.none(),
        widget=forms.SelectMultiple(attrs={'size': 8}),
        required=True,
    )

    def __init__(self, *args, **kwargs):
        courses = kwargs.pop('courses', None)
        super(AddClassCourseForm, self).__init__(*args, **kwargs)
        if courses is not None:
            self.fields['courses'].queryset = courses
        self.apply_classes()


class ManageClassCourseForm(forms.Form, StyledFormMixin):
    action = forms.ChoiceField(
        label='处理方式',
        choices=(
            ('unbind', '批量解绑'),
            ('move', '重分配到其他班级'),
        ),
    )
    courses = forms.ModelMultipleChoiceField(
        label='当前班级课程',
        queryset=Course.objects.none(),
        widget=forms.SelectMultiple(attrs={'size': 8}),
        required=True,
    )
    target_class = forms.ModelChoiceField(
        label='目标班级',
        queryset=TeachingClass.objects.none(),
        required=False,
    )

    def __init__(self, *args, **kwargs):
        courses = kwargs.pop('courses', None)
        target_classes = kwargs.pop('target_classes', None)
        super(ManageClassCourseForm, self).__init__(*args, **kwargs)
        if courses is not None:
            self.fields['courses'].queryset = courses
        if target_classes is not None:
            self.fields['target_class'].queryset = target_classes
        self.apply_classes()

    def clean(self):
        cleaned = super(ManageClassCourseForm, self).clean()
        if cleaned.get('action') == 'move' and not cleaned.get('target_class'):
            self.add_error('target_class', '请选择目标班级。')
        return cleaned


class ScoringConfigForm(forms.ModelForm, StyledFormMixin):
    class Meta:
        model = ScoringConfig
        fields = (
            'semantic_enabled',
            'max_similarity_weight',
            'average_similarity_weight',
            'risk_hit_weight',
            'semantic_hit_weight',
            'parse_failure_penalty',
            'short_text_penalty',
            'short_text_threshold',
            'urgent_priority_score',
            'review_priority_score',
        )
        labels = {
            'semantic_enabled': '启用深度语义增强',
            'max_similarity_weight': '最高相似度权重',
            'average_similarity_weight': '平均相似度权重',
            'risk_hit_weight': '风险命中权重',
            'semantic_hit_weight': '语义改写权重',
            'parse_failure_penalty': '解析失败扣分',
            'short_text_penalty': '短文本扣分',
            'short_text_threshold': '短文本阈值',
            'urgent_priority_score': '高优先级复核分界',
            'review_priority_score': '中优先级复核分界',
        }

    def __init__(self, *args, **kwargs):
        super(ScoringConfigForm, self).__init__(*args, **kwargs)
        self.apply_classes()
