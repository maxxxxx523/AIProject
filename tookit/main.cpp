#include "TaskManager.h"
#include <cstdlib>
#include <iostream>
#include <limits>
#include <windows.h>

// 清空 cin 错误状态并丢弃缓冲区残留
static void clearInput()
{
	std::cin.clear();
	std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
}

// 暂停等待用户按回车
static void pause()
{
	std::cout << "\n按回车键继续...";
	std::cin.get();
}

int main()
{
	SetConsoleOutputCP(CP_UTF8);
	TaskManager tm; // 构造函数自动调用 loadFromFile()

	int choice = 0;
	while (true)
	{
		system("cls"); // 每次操作后清屏，只显示当前页面
		std::cout << "[已加载]     当前任务数: " << tm.getTaskCount() << "\n";
		std::cout << "===== Todo任务管理器 =====\n"

				  << "1. 查看所有任务\n"
				  << "2. 添加新任务\n"
				  << "3. 修改任务\n"
				  << "4. 删除任务\n"
				  << "5. 按优先级排序\n"
				  << "6. 查看逾期任务\n"
				  << "7. 保存并退出\n"
				  << "==========================\n"
				  << "请选择 (1-7): ";

		if (!(std::cin >> choice))
		{
			std::cout << "[错误] 请输入数字\n";
			clearInput();
			pause();
			continue;
		}
		clearInput(); // 吃掉菜单输入后的换行符

		switch (choice)
		{
		case 1:
		{
			tm.show_all_tasks();
			break;
		}
		case 2:
		{
			tm.addTask();
			clearInput(); // addTask 内 cin>> 留了换行符
			break;
		}
		case 3:
		{
			int id;
			std::cout << "请输入要标记完成的任务ID: ";
			if (!(std::cin >> id))
			{
				std::cout << "[错误] 请输入有效ID\n";
				clearInput();
				break;
			}
			clearInput();
			int c;
			
			std::cout << "\t1.修改描述\t" << std::endl;
			std::cout << "\t2.修改完成状态\t" << std::endl;
			std::cin >> c;
			if(c==1)
			{
				tm.set_discription(id);
			}
			else if(c==2)
			{
				tm.markTaskComplete(id);
			}
			else
			{
				std::cout << "请输入正确编号！" << std::endl;
			}
			break;
		}
		case 4:
		{
			int id;
			std::cout << "请输入要删除的任务ID: ";
			if (!(std::cin >> id))
			{
				std::cout << "[错误] 请输入有效ID\n";
				clearInput();
				break;
			}
			clearInput();
			if (tm.deleteTask(id))
			{
				std::cout << "[完成] 任务 ID=" << id << " 已删除" << std::endl;
			}
			else
			{
				std::cout << "[错误] 未找到 ID=" << id << " 的任务" << std::endl;
			}
			break;
		}
		case 5:
		{
			std::cout << "=======按优先级排序======" << std::endl;
			tm.listTasksByPriority();
			break;
		}
		case 6:
		{
			tm.listOverdueTasks();
			break;
		}
		case 7:
		{
			tm.saveToFile();
			std::cout << "再见!\n";
			return 0;
		}
		default:
		{
			std::cout << "[错误] 无效选项，请输入 1-7\n";
			break;
		}
		}
		pause(); // 等待用户查看结果后按回车继续
	}

	return 0;
}
