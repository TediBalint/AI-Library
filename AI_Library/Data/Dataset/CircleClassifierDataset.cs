using AI_Library.Model.Engine;
using AI_Library.Utils;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Data.Dataset
{
	public class CircleClassifierDataset : Dataset
	{
		public CircleClassifierDataset(
			int samples = 100,
			double center_X = 0.0,
			double center_Y = 0.0, 
			double radius = 1.0, 
			double area = 1.5,
			int random_state=42
		)
		: base(
			  RandomGen.GetRandMat([center_X - radius * area, center_Y - radius * area], [center_X + radius * area, center_Y + radius * area], samples, 2),
			  x => GenFunc(x, center_X, center_Y, radius))
		{
		}
		private static Value GenFunc(List<Value> x, double center_X, double center_Y, double radius)
		{

			double dx = x[0].data - center_X;
			double dy = x[1].data - center_Y;
			double distance = Math.Sqrt(dx * dx + dy * dy);
			Debug.WriteLine($"X: {x[0].data} | Y: {x[1].data} | Dist: {distance} | Rad: {radius}");
			return new Value(distance <= radius ? 1.0 : 0.0);
		}

	}
}
